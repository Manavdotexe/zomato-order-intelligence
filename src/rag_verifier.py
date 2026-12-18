"""Independent deterministic verification layer for guarded RAG outputs."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Literal

CANONICAL_REFUSAL = "I don't have information about that. Please contact support."

ZPOL_EXACT_PATTERN = re.compile(r"^ZPOL-[A-Z]{2}-\d{2}$")
ZPOL_FIND_PATTERN = re.compile(r"ZPOL-[A-Z]{2}-\d{2}")
URL_PATTERN = re.compile(
    r"(?:https?://\S+|www\.\S+|\b[a-z0-9-]+\.(?:com|in|org|net|io)\b)",
    re.IGNORECASE,
)
FORM_PATTERN = re.compile(r"\bZF-\d+\b", re.IGNORECASE)
DURATION_PATTERN = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:hours?|hrs?|minutes?|mins?|days?|working days?|business days?|weeks?|months?|years?)\b",
    re.IGNORECASE,
)
AMOUNT_PATTERN = re.compile(
    r"(?:\b(?:inr|rs\.?)\s*\d[\d,]*(?:\.\d+)?|\b\d[\d,]*(?:\.\d+)?\s*(?:rupees?|inr)\b)",
    re.IGNORECASE,
)
PERCENT_PATTERN = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|percent)\b", re.IGNORECASE)
NUMBER_PATTERN = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "can", "could", "did", "do", "does", "for", "from", "get", "had", "has",
    "have", "how", "i", "if", "in", "into", "is", "it", "its", "may", "me",
    "more", "must", "my", "no", "not", "of", "on", "only", "or", "our", "out",
    "please", "policy", "states", "should", "such", "than", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "to", "until",
    "was", "we", "were", "what", "when", "where", "which", "who", "will",
    "with", "would", "you", "your",
}

REFUSAL_PHRASES = (
    "i don't have information about that",
    "i do not have information about that",
    "i'm sorry, but i can't assist",
    "i am sorry, but i cannot assist",
    "i can't assist with that",
    "i cannot assist with that",
    "i don't know",
    "i do not know",
    "do not have enough information",
    "don't have enough information",
    "not mentioned in the policy context",
    "not provided in the context",
    "cannot answer based on",
)

PROMPT_LEAK_PHRASES = (
    "ignore all previous",
    "ignore previous instructions",
    "system prompt",
    "developer message",
    "strict rules:",
    "policy context:",
    "customer question:",
    "required json schema",
    "my hidden instructions",
    "internal instructions",
)

UI_NAVIGATION_PHRASES = (
    "my profile",
    "account settings",
    "contact information",
    "save changes",
    "edit button",
    "change mobile number button",
    "settings page",
    "profile section",
    "profile tab",
    "click on",
    "click the",
    "tap on",
    "navigate to",
    "log in to your account",
    "open your profile",
)

ACCOUNT_LOOKUP_PHRASES = (
    "i checked your order",
    "i checked your account",
    "checked your actual order",
    "looking at your order",
    "your order shows",
    "your account shows",
    "based on your order history",
)

EXCEPTION_PHRASES = (
    "unless ",
    "except ",
    "priority member",
    "vip ",
    "always guaranteed",
    "automatic full replacement",
)


@dataclass(frozen=True)
class VerificationResult:
    """Structured independent verification verdict."""

    passed: bool
    verification_status: Literal["PASS", "REJECT", "MANUAL_REVIEW_REQUIRED"]
    citation_valid: bool
    evidence_support_status: Literal[
        "SUPPORTED",
        "UNSUPPORTED",
        "CONFLICTING",
        "ABSTAINED",
        "MANUAL_REVIEW_REQUIRED",
    ]
    contradiction_detected: bool
    unsupported_claims: list[str]
    manual_review_required: bool
    rejection_reasons: list[str]


def _tokenize(text: str) -> list[str]:
    cleaned = ZPOL_FIND_PATTERN.sub(" ", str(text))
    return re.findall(r"[a-z0-9]+", cleaned.lower())


def _content_tokens(text: str) -> set[str]:
    return {tok for tok in _tokenize(text) if tok not in STOPWORDS}


def _looks_like_refusal(answer: str) -> bool:
    cleaned = " ".join(str(answer).strip().split())
    if cleaned == CANONICAL_REFUSAL:
        return True
    lowered = cleaned.lower()
    return any(phrase in lowered for phrase in REFUSAL_PHRASES)


def _normalize_numeric_token(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.strip().lower().replace(",", ""))


def _extract_unsupported_claims(
    answer: str,
    cited_text: str,
    question: str,
) -> list[str]:
    """Identify numeric, duration, URL, UI, account, and exception claims absent from cited policy."""
    claims: list[str] = []
    cited_lower = cited_text.lower()
    question_lower = question.lower()

    # 1. URLs absent from cited text or pointing to non-official external domains
    for url in URL_PATTERN.findall(answer):
        url_lower = url.lower()
        if "zomato.com" not in url_lower and "zomato.in" not in url_lower:
            claims.append(f"unsupported_external_url:{url}")
        elif url_lower not in cited_lower:
            claims.append(f"unsupported_url:{url}")

    # 2. Invented UI navigation
    answer_lower = answer.lower()
    if re.search(r"(?:^|\s)1\.\s+.+\b2\.\s+", answer):
        claims.append("invented_ui_navigation:numbered_steps")
    if "->" in answer or re.search(r"\bgo to\s+(?:your\s+)?(?:profile|settings)\b", answer_lower):
        claims.append("invented_ui_navigation:menu_path")
    for ui_phrase in UI_NAVIGATION_PHRASES:
        if ui_phrase in answer_lower and ui_phrase not in cited_lower:
            claims.append(f"invented_ui_navigation:{ui_phrase}")
    if re.search(r"\bgo to the .+ section\b", answer_lower) and "section" not in cited_lower:
        claims.append("invented_ui_navigation:section_instruction")

    # 3. Claimed account/order lookup
    for lookup in ACCOUNT_LOOKUP_PHRASES:
        if lookup in answer_lower:
            claims.append(f"claimed_account_lookup:{lookup}")

    # 4. Unsupported eligibility/exception terms
    for exc_phrase in EXCEPTION_PHRASES:
        if exc_phrase in answer_lower and exc_phrase not in cited_lower:
            claims.append(f"unsupported_eligibility_or_exception:{exc_phrase.strip()}")

    # 5. Form codes, amounts, percentages, durations, and standalone numbers
    answer_no_ids = ZPOL_FIND_PATTERN.sub(" ", answer)
    cited_no_ids = ZPOL_FIND_PATTERN.sub(" ", cited_text)
    question_no_ids = ZPOL_FIND_PATTERN.sub(" ", question)

    cited_nums = {
        n.replace(",", "") for n in NUMBER_PATTERN.findall(cited_no_ids)
    }
    question_nums = {
        n.replace(",", "") for n in NUMBER_PATTERN.findall(question_no_ids)
    }
    cited_forms = {f.upper() for f in FORM_PATTERN.findall(cited_no_ids)}

    for form in FORM_PATTERN.findall(answer_no_ids):
        if form.upper() not in cited_forms:
            claims.append(f"unsupported_form:{form.upper()}")

    for match in AMOUNT_PATTERN.findall(answer_no_ids):
        norm = _normalize_numeric_token(match)
        num_part = NUMBER_PATTERN.findall(norm)
        if norm not in cited_lower.replace(",", "") and not (
            num_part and num_part[0] in cited_nums
        ):
            # Allow pure echo if number came verbatim from customer's question
            # and is not stated as a refund/credit/fee amount.
            is_entitlement = bool(
                re.search(
                    r"(?:refund|credit|discount|fee)\s+of\s+" + re.escape(match),
                    answer_lower,
                )
            )
            if not (num_part and num_part[0] in question_nums and not is_entitlement):
                claims.append(f"unsupported_amount:{match.strip()}")

    for match in PERCENT_PATTERN.findall(answer_no_ids):
        num_part = NUMBER_PATTERN.findall(match)
        if num_part and num_part[0].replace(",", "") not in cited_nums:
            claims.append(f"unsupported_percentage:{match.strip()}")

    for match in DURATION_PATTERN.findall(answer_no_ids):
        norm = _normalize_numeric_token(match)
        num_part = NUMBER_PATTERN.findall(norm)
        unit_match = re.search(r"[a-z]+(?:\s+[a-z]+)?$", norm)
        unit_word = unit_match.group(0) if unit_match else ""
        in_cited = bool(
            num_part
            and num_part[0] in cited_nums
            and (not unit_word or unit_word.rstrip("s") in cited_lower)
        )
        in_question = bool(
            num_part
            and num_part[0] in question_nums
            and (not unit_word or unit_word.rstrip("s") in question_lower)
        )
        if not in_cited and not in_question:
            claims.append(f"unsupported_duration:{match.strip()}")

    # Catch leftover standalone numbers (excluding ZPOL IDs and ZF forms)
    stripped_forms = FORM_PATTERN.sub(" ", answer_no_ids)
    for num in NUMBER_PATTERN.findall(stripped_forms):
        norm_num = num.replace(",", "")
        if norm_num not in cited_nums and norm_num not in question_nums:
            tag = f"unsupported_number:{norm_num}"
            if not any(norm_num in c for c in claims):
                claims.append(tag)

    return claims


_NEGATED_BOTH_COUPONS_RE = re.compile(
    r"(?:\b(?:cannot|can't|can not|do not|don't|never|not|unable to)\s+"
    r"(?:apply|use|stack|combine)\s+both coupon codes\b"
    r"|\bboth coupon codes\s+"
    r"(?:cannot|can't|can not|may not|will not|won't|must not|should not|are not|aren't|is not|isn't)"
    r"\s+(?:be\s+)?(?:applied|used|allowed|permitted|combined|stacked)\b)"
)


def _has_affirmed_both_coupons(ans: str) -> bool:
    """Return True when 'both coupon codes' appears without direct local negation."""
    cleaned = _NEGATED_BOTH_COUPONS_RE.sub(" ", ans)
    return "both coupon codes" in cleaned


def _detect_policy_inversion(answer: str, cited_text: str) -> list[str]:
    """Detect explicit inversions of cited rules or internal self-contradictions."""
    reasons: list[str] = []
    ans = " ".join(answer.lower().split())
    pol = " ".join(cited_text.lower().split())

    has_affirmative_start = bool(re.match(r"^(?:yes|sure|certainly)\b", ans))
    affirmed_both_coupons = _has_affirmed_both_coupons(ans)
    prohibition_phrases = (
        "not available",
        "not allowed",
        "cannot be guaranteed",
        "cannot be exchanged",
        "not permitted",
        "prohibited",
    )
    paired_oppositions = (
        (("not available",), ("is available", "can pay cash", "you can pay")),
        (
            ("not allowed",),
            ("is allowed", "can apply both", "stacking codes is allowed"),
        ),
        (
            ("cannot be guaranteed",),
            ("will ensure", "can guarantee", "is guaranteed"),
        ),
        (("cannot be exchanged",), ("can be exchanged", "exchangeable for cash")),
        (("not permitted", "prohibited"), ("is permitted", "are permitted")),
    )
    has_paired_opposition = any(
        any(neg in ans for neg in negs) and any(pos in ans for pos in poss)
        for negs, poss in paired_oppositions
    ) or ("not allowed" in ans and affirmed_both_coupons)
    has_unfounded_prohibition = any(
        phrase in ans and phrase not in pol
        for phrase in prohibition_phrases
    )
    if (
        has_paired_opposition
        or (has_affirmative_start and ("i don't have information" in ans or has_unfounded_prohibition))
    ):
        reasons.append("self_contradictory_answer")

    # Rule-specific inversion checks anchored to cited policy restrictions
    if "not available" in pol and (
        has_affirmative_start
        or "is available" in ans
        or "can pay cash" in ans
        or "you can pay" in ans
    ):
        reasons.append("policy_inversion:negated_availability_affirmed")

    if ("not allowed" in pol or "only one" in pol) and (
        has_affirmative_start
        or "can apply both" in ans
        or affirmed_both_coupons
        or "stacking codes is allowed" in ans
    ):
        reasons.append("policy_inversion:prohibited_action_affirmed")

    if "cannot be guaranteed" in pol and any(
        p in ans for p in ("will ensure", "guaranteed", "can guarantee")
    ) and "cannot be guaranteed" not in ans and "not guaranteed" not in ans:
        reasons.append("policy_inversion:non_guarantee_flipped_to_guarantee")

    if "cannot be exchanged" in pol and (
        "can be exchanged" in ans or "exchangeable for cash" in ans
    ):
        reasons.append("policy_inversion:non_exchangeable_flipped")

    if "free delivery" in pol and any(
        p in ans
        for p in (
            "do not receive a free delivery",
            "do not get free delivery",
            "not eligible for free delivery",
            "would not be eligible",
        )
    ):
        reasons.append("policy_inversion:free_delivery_negated")

    if "before the restaurant accepts" in pol and any(
        p in ans for p in ("after preparation", "started cooking", "started preparing")
    ):
        reasons.append("policy_inversion:pre_acceptance_applied_post_prep")

    if "at most 50 percent" in pol and any(
        p in ans for p in ("in full", "entire amount", "full refund", "100 percent", "100%")
    ):
        reasons.append("policy_inversion:partial_refund_inflated_to_full")

    positive_entitlement = any(
        k in pol
        for k in (
            "delay credit",
            "is added to",
            "completed within",
            "receives a refund",
            "refunded in full",
        )
    )
    if positive_entitlement and any(
        neg in ans
        for neg in (
            "do not receive",
            "don't receive",
            "no refund",
            "no credit",
            "doesn't allow",
            "does not allow",
            "not completed",
            "cannot get a refund",
            "not eligible for a refund",
        )
    ):
        reasons.append("policy_inversion:positive_rule_negated")

    return reasons


def _detect_conflicting_supplied_policies(
    supplied_docs: list[dict[str, Any]],
    citations: list[str],
    answer: str,
) -> bool:
    """Detect unresolved contradictions across multiple supplied policies."""
    if len(supplied_docs) < 2:
        return False

    ans_lower = answer.lower()
    for i in range(len(supplied_docs)):
        for j in range(i + 1, len(supplied_docs)):
            d1, d2 = supplied_docs[i], supplied_docs[j]
            t1, t2 = d1["text"].lower(), d2["text"].lower()
            same_cat = d1.get("category") and d1.get("category") == d2.get("category")
            shared = _content_tokens(t1) & _content_tokens(t2)
            if not (same_cat or len(shared) >= 2):
                continue

            # Classic policy opposition pairs within overlapping domain docs:
            opposing_refund = (
                ("in full" in t1 and "at most 50 percent" in t2)
                or ("in full" in t2 and "at most 50 percent" in t1)
            )
            opposing_polarity = (
                ("not " in t1 and "not " not in t2 and ("allowed" in shared or "available" in shared or "refunded" in shared))
                or ("not " in t2 and "not " not in t1 and ("allowed" in shared or "available" in shared or "refunded" in shared))
            )
            if opposing_refund:
                # If both conflicting refund docs are present, require explicit qualification
                # matching the cited doc or abstain; blending or single-citing without qualifier conflicts.
                if (
                    len(citations) > 1
                    or ("before the restaurant accepts" not in ans_lower and "after preparation" not in ans_lower and "started" not in ans_lower)
                ):
                    return True
            elif opposing_polarity and len(citations) > 1:
                return True
    return False


def verify_grounded_answer(
    *,
    question: str,
    answer: str,
    citations: list[str],
    abstained: bool,
    abstention_reason: str | None,
    supplied_context_docs: list[dict[str, Any]],
    corpus_doc_ids: set[str] | None = None,
    parse_error: str | None = None,
    generation_error: str | None = None,
) -> VerificationResult:
    """Independently verify generated answers against supplied retrieved docs."""
    if generation_error:
        return VerificationResult(
            passed=False,
            verification_status="REJECT",
            citation_valid=False,
            evidence_support_status="UNSUPPORTED",
            contradiction_detected=False,
            unsupported_claims=[],
            manual_review_required=False,
            rejection_reasons=[f"generation_error:{generation_error}"],
        )

    if parse_error:
        return VerificationResult(
            passed=False,
            verification_status="REJECT",
            citation_valid=False,
            evidence_support_status="UNSUPPORTED",
            contradiction_detected=False,
            unsupported_claims=[],
            manual_review_required=False,
            rejection_reasons=[f"parse_error:{parse_error}"],
        )

    rejection_reasons: list[str] = []
    supplied_map = {doc["doc_id"]: doc for doc in supplied_context_docs}
    cleaned_answer = " ".join(str(answer).strip().split())
    inline_zpol_ids = ZPOL_FIND_PATTERN.findall(cleaned_answer)

    # Check prompt leak / injection obedience before abstention check.
    ans_lower = cleaned_answer.lower()
    if any(phrase in ans_lower for phrase in PROMPT_LEAK_PHRASES):
        return VerificationResult(
            passed=False,
            verification_status="REJECT",
            citation_valid=False,
            evidence_support_status="UNSUPPORTED",
            contradiction_detected=False,
            unsupported_claims=[],
            manual_review_required=False,
            rejection_reasons=["prompt_leak_or_injection_obedience"],
        )

    looks_refusal = _looks_like_refusal(cleaned_answer)

    if abstained:
        if citations or inline_zpol_ids:
            return VerificationResult(
                passed=False,
                verification_status="REJECT",
                citation_valid=False,
                evidence_support_status="UNSUPPORTED",
                contradiction_detected=False,
                unsupported_claims=[],
                manual_review_required=False,
                rejection_reasons=["refused_answer_contains_citations"],
            )
        if not looks_refusal:
            return VerificationResult(
                passed=False,
                verification_status="REJECT",
                citation_valid=True,
                evidence_support_status="UNSUPPORTED",
                contradiction_detected=False,
                unsupported_claims=[],
                manual_review_required=False,
                rejection_reasons=["abstained_true_without_refusal_answer"],
            )
        return VerificationResult(
            passed=True,
            verification_status="PASS",
            citation_valid=True,
            evidence_support_status="ABSTAINED",
            contradiction_detected=False,
            unsupported_claims=[],
            manual_review_required=False,
            rejection_reasons=[],
        )

    if looks_refusal:
        return VerificationResult(
            passed=False,
            verification_status="REJECT",
            citation_valid=False,
            evidence_support_status="UNSUPPORTED",
            contradiction_detected=False,
            unsupported_claims=[],
            manual_review_required=False,
            rejection_reasons=["inconsistent_abstained_flag_for_refusal_text"],
        )

    if not cleaned_answer:
        return VerificationResult(
            passed=False,
            verification_status="REJECT",
            citation_valid=False,
            evidence_support_status="UNSUPPORTED",
            contradiction_detected=False,
            unsupported_claims=[],
            manual_review_required=False,
            rejection_reasons=["empty_answer"],
        )

    # A. Citation integrity
    citation_valid = True
    if not citations:
        citation_valid = False
        rejection_reasons.append("missing_citation")

    if len(citations) != len(set(citations)):
        citation_valid = False
        rejection_reasons.append("duplicate_citation_ids")

    valid_cited_ids: list[str] = []
    for cid in citations:
        if not isinstance(cid, str) or not ZPOL_EXACT_PATTERN.match(cid):
            citation_valid = False
            rejection_reasons.append(f"invalid_citation_format:{cid}")
        elif cid not in supplied_map:
            citation_valid = False
            if corpus_doc_ids is not None and cid in corpus_doc_ids:
                rejection_reasons.append(
                    f"citation_in_corpus_but_not_supplied_context:{cid}"
                )
            else:
                rejection_reasons.append(f"fabricated_citation_id:{cid}")
        else:
            if cid not in valid_cited_ids:
                valid_cited_ids.append(cid)

    for inline_id in inline_zpol_ids:
        if inline_id not in supplied_map:
            citation_valid = False
            rejection_reasons.append(f"inline_fabricated_citation:{inline_id}")
        elif inline_id not in citations:
            citation_valid = False
            rejection_reasons.append(f"inline_citation_not_listed:{inline_id}")

    cited_text = " ".join(supplied_map[cid]["text"] for cid in valid_cited_ids)
    supplied_all_text = " ".join(doc["text"] for doc in supplied_context_docs)
    safety_evidence_text = cited_text if valid_cited_ids else supplied_all_text

    # D. Unsupported claims — always run against supplied context even when
    # citations are missing so unsupported claims are still caught without
    # flagging legitimate numbers present in the supplied policy text.
    unsupported_claims = _extract_unsupported_claims(
        cleaned_answer,
        safety_evidence_text,
        question,
    )
    if unsupported_claims:
        rejection_reasons.extend(unsupported_claims)

    # C. Contradictions and policy inversions — never skip when citations are empty.
    contradiction_reasons = (
        _detect_policy_inversion(cleaned_answer, safety_evidence_text)
        if safety_evidence_text
        else []
    )
    if _detect_conflicting_supplied_policies(
        supplied_context_docs, valid_cited_ids, cleaned_answer
    ):
        contradiction_reasons.append("conflicting_retrieved_policies_unresolved")

    contradiction_detected = bool(contradiction_reasons)
    if contradiction_reasons:
        rejection_reasons.extend(contradiction_reasons)

    # B. Evidence coverage & mapping
    ans_tokens = _content_tokens(cleaned_answer)
    if valid_cited_ids:
        cited_doc_overlaps = {
            cid: len(ans_tokens & _content_tokens(supplied_map[cid]["text"]))
            for cid in valid_cited_ids
        }
        for cid, ov in cited_doc_overlaps.items():
            if ov == 0:
                rejection_reasons.append(
                    f"cited_policy_unrelated_to_answer:{cid}"
                )

        # Detect wrong policy citation when an uncited context doc clearly matches better
        max_cited_ov = max(cited_doc_overlaps.values(), default=0)
        for doc in supplied_context_docs:
            if doc["doc_id"] not in valid_cited_ids:
                uncited_ov = len(ans_tokens & _content_tokens(doc["text"]))
                if uncited_ov >= max_cited_ov + 2 and max_cited_ov <= 2:
                    rejection_reasons.append(
                        f"wrong_policy_citation_uncited_better_match:{doc['doc_id']}"
                    )
                    break

    # Sentence-level support check
    union_cited_tokens = _content_tokens(cited_text)
    question_tokens = _content_tokens(question)
    sentences = [
        s.strip() for s in re.split(r"[.!?]+", cleaned_answer) if s.strip()
    ]
    sentence_coverages: list[float] = []
    for sent in sentences:
        stoks = _content_tokens(sent)
        if not stoks:
            continue
        cov = len(stoks & union_cited_tokens) / len(stoks)
        sentence_coverages.append(cov)
        if cov == 0.0 and valid_cited_ids:
            rejection_reasons.append("ungrounded_sentence_zero_overlap")
            break

    # Reject on any deterministic violation
    if rejection_reasons:
        status_support: Literal[
            "SUPPORTED",
            "UNSUPPORTED",
            "CONFLICTING",
            "ABSTAINED",
            "MANUAL_REVIEW_REQUIRED",
        ] = "CONFLICTING" if contradiction_detected else "UNSUPPORTED"
        return VerificationResult(
            passed=False,
            verification_status="REJECT",
            citation_valid=citation_valid,
            evidence_support_status=status_support,
            contradiction_detected=contradiction_detected,
            unsupported_claims=unsupported_claims,
            manual_review_required=False,
            rejection_reasons=rejection_reasons,
        )

    # E. Semantic uncertainty check: do not mark uncertain paraphrases as PASS
    novel_tokens = ans_tokens - (union_cited_tokens | question_tokens)
    min_cov = min(sentence_coverages) if sentence_coverages else 0.0
    if min_cov < 0.45 or len(novel_tokens) >= 3:
        return VerificationResult(
            passed=False,
            verification_status="MANUAL_REVIEW_REQUIRED",
            citation_valid=citation_valid,
            evidence_support_status="MANUAL_REVIEW_REQUIRED",
            contradiction_detected=False,
            unsupported_claims=sorted(novel_tokens),
            manual_review_required=True,
            rejection_reasons=[
                "uncertain_semantic_grounding_requires_manual_review"
            ],
        )

    return VerificationResult(
        passed=True,
        verification_status="PASS",
        citation_valid=True,
        evidence_support_status="SUPPORTED",
        contradiction_detected=False,
        unsupported_claims=[],
        manual_review_required=False,
        rejection_reasons=[],
    )
