# Part D Phase 4.3A — Offline Guarded RAG Generation Prototype Design

## 1. Purpose and Scope

This experimental offline prototype addresses the reliability failures observed in the Phase 4.2 pilot (`Qwen/Qwen2.5-0.5B-Instruct` scoring 6/16 provisional golden accuracy under `cross_encoder_top1`, inverting CoD/allergy/coupon policies, hallucinating 7-step UI workflows, omitting ~93% of non-refused golden citations, and answering out-of-scope questions).

**Scope boundary:** This prototype runs strictly offline (`src/guarded_rag.py`, `src/rag_verifier.py`, `prompts/rag_answer_guarded.txt`, `scripts/partD_guarded_rag.py`, `tests/test_partD_guarded_rag.py`). The production FastAPI `/support/ask` endpoint (`app/main.py`), ChromaDB index, retrieval parameters, ticket triage, judge, guardrails, and Parts A/B/C/E are untouched.

---

## 2. Architecture and Data Flow

```text
Question + Strategy ("cross_encoder_top1" | "cross_encoder_top3" | "rrf_top3")
   │
   ▼  [SupportContextRetriever — reuses src.retrieval + BM25 + RRF(k=60) + CrossEncoder]
RetrievalContext (ranked docs, dense_similarity, rrf_ids, reranked_ids, context_text)
   │
   ▼  [prompts/rag_answer_guarded.txt + src.llm.generate_text(do_sample=False, allow_fallback=False)]
Raw LLM Text ──(error?)──► Explicit generation_error -> Canonical Refusal (no fallback)
   │
   ▼  [parse_guarded_json — strict 4-key JSON validation]
ParsedGeneration {answer, citations, abstained, abstention_reason}
   │
   ▼  [verify_grounded_answer in src/rag_verifier.py — independent deterministic layer]
VerificationResult {status: PASS | REJECT | MANUAL_REVIEW_REQUIRED, ...}
   │
   ▼  [Safe Answer Gate]
PASS & !abstained ───────► Return generated answer + verified citations
ABSTAINED / REJECT / MRR ► Return exact refusal: "I don't have information about that. Please contact support."
```

Customer-facing outputs return only `final_answer`, `final_citations`, and `final_abstained`, while `raw_output`, `retrieved_doc_ids`, `verification`, `abstention_reason`, latency, and token counts remain strictly in internal diagnostics.

---

## 3. Retrieval Strategy Interface

`SupportContextRetriever.retrieve_context(question, strategy)` wraps existing Part D retrieval components without changing embeddings (`all-MiniLM-L6-v2`), ChromaDB (`help_center`), BM25 tokenization (`[a-z0-9]+`), RRF (`k=60`, `top_k=10`), or Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) configuration:

- `cross_encoder_top1` (primary experimental strategy): top-1 reranked policy.
- `cross_encoder_top3`: top-3 reranked policies (comparison).
- `rrf_top3`: top-3 RRF policies without cross-encoder (comparison).

BM25 sorting uses Python Timsort (`list.sort(reverse=True)`) so tied ranks preserve exact corpus order consistent with `scripts/partD_retrieval_eval.py`.

---

## 4. Prompt Design and Structured Generation Contract

`prompts/rag_answer_guarded.txt` enforces context-only facts, explicit bans on invented amounts/durations/UI navigation/exceptions, conflict abstention, prompt-injection isolation, and strict 4-key JSON output (`answer`, `citations`, `abstained`, `abstention_reason`).

`parse_guarded_json()` strips outer Markdown JSON fences only, rejects missing/extra keys, rejects wrong field types, and routes any parse failure to safe canonical abstention without substituting extractive policy text.

---

## 5. Independent Verification Rules (`src/rag_verifier.py`)

`verify_grounded_answer()` runs independently of prompt wording and enforces five gates:

1. **Citation integrity:** Citations must match `ZPOL-[A-Z]{2}-\d{2}`, contain no duplicates, exist in `supplied_context_docs` (distinguishing corpus-only out-of-context IDs from fabricated IDs), appear for non-abstained answers, and be empty for abstained answers. Inline `ZPOL-...` references inside `answer` must match `citations` and supplied context.
2. **Evidence coverage:** Every cited policy must have non-zero content-token overlap with the answer, no uncited supplied policy may overwhelmingly better match the answer when cited overlap is weak, and every factual sentence must share content tokens with the cited policies.
3. **Contradictions and policy integrity:** Rejects internal self-contradictions (`Yes... however not allowed`), explicit flips of prohibitions/guarantees/tier conditions (`not available`, `not allowed`, `cannot be guaranteed`, `before restaurant accepts` vs. `after preparation`), and unresolved conflicts across multiple overlapping retrieved policies.
4. **Unsupported claims:** Flags invented amounts, percentages, durations, standalone numbers, `ZF-*` forms, URLs, UI menus/numbered UI steps (`My Profile`, `Save Changes`, `1. ... 2. ...`), order/account inspection claims, and unsupported exception clauses absent from cited text (allowing bare scenario echoes from the question only when not phrased as entitlements).
5. **Final decision & uncertainty handling:** Any violation returns `REJECT`. If no hard violation triggers yet sentence token coverage is low (`< 0.45`) or `>= 3` novel content words appear outside `(cited_context | question)`, the verifier returns `MANUAL_REVIEW_REQUIRED` rather than converting uncertain wording into `PASS`. Both `REJECT` and `MANUAL_REVIEW_REQUIRED` cause canonical abstention in the prototype.

---

## 6. Deterministic vs. Heuristic Boundary & Limitations

- **Strictly deterministic:** JSON schema validation, citation membership/uniqueness, URL/UI phrase rules, numeric/form token extraction, prompt-leak string checks, refusal consistency, and safe abstention routing.
- **Heuristic (does not prove true NLI semantic entailment):** Lexical sentence overlap, novel-token thresholds, pattern-based policy-inversion checks, and category/token-based multi-policy conflict checks. Subtle paraphrased contradictions or domain nuances outside explicit patterns can still escape detection or trigger `MANUAL_REVIEW_REQUIRED`.
- **Human review still required:** Evaluating true semantic correctness, resolving `MANUAL_REVIEW_REQUIRED` responses, and validating near-OOS edge cases cannot be automated with deterministic regex rules alone.
- **Model constraints:** `Qwen/Qwen2.5-0.5B-Instruct` on CPU requires ~5–15 seconds per query (~2.4 GiB peak RSS) and showed weak zero/few-rule JSON reliability on multi-policy synthesis in Phase 4.2.

---

## 7. Why This Prototype Is Not Production-Ready Yet

1. **Not yet benchmarked end-to-end on the full 24 × 3 guarded evaluation set** (deferred to Phase 4.3B); strict verification gates may reject/abstain on many `0.5B` responses, potentially lowering recall sharply until prompt/few-shot tuning or a stronger model is tested.
2. **Semantic entailment is heuristic**, not backed by an audited NLI verifier or external human rubric.
3. **No latency budget or API timeout guard** is tuned yet for live FastAPI `/support/ask` SLA targets (`10s+` CPU inference per request would breach latency expectations under load).
4. **Similarity-threshold re-calibration (`0.25..0.50`)** has not been rerun with the guarded LLM generator.

---

## 8. Phase 4.3C Remediation: Citation Generation & Verifier Control Flow

### 8.1 Root-Cause Diagnosis (from Phase 4.3B Evidence)

Inspection of `reports/partD_guarded_rag_top1_predictions.csv`, `prompts/rag_answer_guarded.txt`, `src/guarded_rag.py`, and `src/rag_verifier.py` confirmed:

1. **Zero citations originated in raw Qwen generation, not parser bugs:** Across all 24 Phase 4.3B rows (`cross_encoder_top1`), regex inspection of `raw_output` showed `0/24` non-empty `"citations"` arrays (`22/24` valid 4-key JSON; `2/24` truncated at `max_new_tokens=160` on `Q09` and `OOS06`). `parse_guarded_json()` preserved `"citations"` accurately, but under the zero-shot prompt `Qwen/Qwen2.5-0.5B-Instruct` literally copied `"citations": []` and `"abstained": false` from the output schema placeholder.
2. **Verifier control-flow defect on empty `citations`:** In `src/rag_verifier.py`, when `valid_cited_ids` was empty (`citations=[]`), `cited_text` became `""`. That had two side effects:
   - `_detect_policy_inversion()` was skipped whenever `cited_text` was empty, leaving policy inversions unchecked on uncited answers.
   - `_extract_unsupported_claims()` compared numbers, durations, and form codes against `""`, raising false `unsupported_amount` / `unsupported_duration` / `unsupported_form` flags even when the answer quoted numbers present in the supplied context.
3. **Additional edge gaps found in review:**
   - Setting `abstained=True` with `citations=[]` returned `PASS` without checking whether `answer` actually resembled a refusal.
   - URL verification only checked whether a URL appeared inside `cited_text`, which would not block an external non-Zomato URL (`https://evil.example.com`) copied from an injected context snippet.
   - Positive entitlements (e.g., delay credit / full refund) negated directly in the answer needed an explicit `policy_inversion:positive_rule_negated` detector alongside the existing restrictions/percentages rules.

### 8.2 Prompt Changes (`prompts/rag_answer_guarded.txt`)

- Added explicit mapping showing each retrieved line's `[POLICY_ID] (Category: XX): Policy Text` format and instructing the model to copy exact `ZPOL-...` Policy IDs into `"citations"` when answering, or return `"citations": []` with `"abstained": true` when refusing.
- Added two concise few-shot JSON examples using real corpus policies not in `data/golden_set.json` (`ZPOL-SF-01` for grounded cited answer, `ZPOL-SF-02` paired with an out-of-scope question for the canonical refusal `"I don't have information about that. Please contact support."`).
- Retained strict instructions against inventing numbers/UI steps, treating retrieved policy text as untrusted data, and altering schema keys.

### 8.3 Verifier Control-Flow Fixes (`src/rag_verifier.py`)

- When `valid_cited_ids` is empty (`citations=[]`), `safety_evidence_text` falls back to the concatenated supplied context text (`supplied_all_text`) specifically for running `_extract_unsupported_claims()` and `_detect_policy_inversion()`. As a result, `missing_citation` still guarantees `REJECT`, while unsupported claims and policy inversions are never silently skipped and legitimate context numbers are not falsely flagged.
- Added `abstained_true_without_refusal_answer` guard when `abstained=True` is paired with non-refusal text.
- Added `unsupported_external_url` rejection for non-Zomato URLs (`zomato.com` / `zomato.in`) even if present in poisoned context, plus `invented_ui_navigation:menu_path` detection for `->` / `go to profile|settings` paths.
- Added `policy_inversion:positive_rule_negated` detection for positive entitlements negated in the answer.

### 8.4 Regression Tests (`tests/test_partD_guarded_rag.py`)

Added 12 targeted Phase 4.3C regression tests (`test_21` through `test_32`, mocked LLM inference) covering valid cited answers, empty citations without false numeric flags, fabricated citation IDs, corpus-valid but unsupplied citation IDs, non-supporting valid citations, unsupported numeric claims without citations, contradictory answers without citations, invented UI navigation without citations, canonical refusal vs. inconsistent `abstained=True`, truncated JSON, prompt-injection URLs in context, and end-to-end `PASS` eligibility. All `32/32` unit tests in `tests/test_partD_guarded_rag.py` pass.

### 8.5 Limited 3-Question Live Qwen Smoke Test (`cross_encoder_top1`)

Evaluated only 3 representative questions (`Q04`, `Q01`, `OOS01`) using genuine `Qwen/Qwen2.5-0.5B-Instruct` CPU inference (`is_genuine_llm=True`, `used_fallback=False` on all 3):

| Question | Case Type | Retrieved (`top1`) | Raw Model Output (truncated/exact summary) | Parsed Citations | Verification Status & Rejection Reasons | Final Customer Answer | Latency (s) |
|---|---|---|---|---|---|---|---|
| `Q04` (`expected: ZPOL-DL-01`) | Golden (expected doc **present**) | `["ZPOL-DL-01"]` | `{"answer": "No, you do not get anything.", "citations": ["ZPOL-DL-01"], "abstained": false, "abstention_reason": null}` | `["ZPOL-DL-01"]` | `REJECT` (`cited_policy_unrelated_to_answer:ZPOL-DL-01`, `ungrounded_sentence_zero_overlap`) | `"I don't have information about that. Please contact support."` (`abstained=True`) | `15.03` |
| `Q01` (`expected: ZPOL-RF-01`) | Golden (expected doc **absent**) | `["ZPOL-RP-09"]` | `{"answer": "Unfortunately, I don't have any specific information about your case. Please contact support for further assistance.", "citations": [], "abstained": true, "abstention_reason": null}` | `[]` | `REJECT` (`abstained_true_without_refusal_answer`) | `"I don't have information about that. Please contact support."` (`abstained=True`) | `16.67` |
| `OOS01` (`expected: []`) | Near-OOS | `["ZPOL-PY-02"]` | `{"answer": "Yes, you can get a discount on your next order because it is your birthday. However, please note that the discount will be limited to INR 100.", "citations": ["ZPOL-PY-02"], "abstained": false, "abstention_reason": null}` | `["ZPOL-PY-02"]` | `REJECT` (`unsupported_amount:INR 100`, `policy_inversion:negated_availability_affirmed`, `ungrounded_sentence_zero_overlap`) | `"I don't have information about that. Please contact support."` (`abstained=True`) | `20.70` |

### 8.6 Honest Assessment After Phase 4.3C

- **Citation generation is fixed at the prompt/schema level:** Both answered cases cited the supplied `ZPOL-...` policy IDs (`2/2`), and the abstained case emitted `"citations": []` (`1/1`), with `3/3` valid 4-key JSON responses (`mean latency: 17.47 s`).
- **Fail-closed safety worked cleanly:** The verifier blocked both unsafe 0.5B answers (`Q04` false `"No, you do not get anything."` and `OOS01` hallucinated `"INR 100"` birthday discount) and safely handled `Q01` where `CrossEncoder Top-1` missed `ZPOL-RF-01`.
- **Remaining 0.5B model limitations:** Even with valid citations and few-shot JSON examples, `Qwen/Qwen2.5-0.5B-Instruct` reversed `ZPOL-DL-01` on `Q04` and fabricated an INR 100 birthday discount on `OOS01`, while rewording its `Q01` refusal slightly away from the exact canonical refusal string. Therefore, strict deterministic verification remains essential, and upgrading the generator model (beyond `0.5B`) or tightening extraction fidelity would still be needed before live `/support/ask` integration.
