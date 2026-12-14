# Part D Phase 4.3D — Guarded RAG Re-evaluation (`cross_encoder_top1`, v2)

## 1. Experiment Configuration

- **Runner & Command:**
  `.\.venv\Scripts\python.exe -u scripts/partD_guarded_rag.py --mode full --strategy cross_encoder_top1 --save-csv reports/partD_guarded_rag_top1_v2_predictions.csv` (exit code `0`)
- **Retrieval Pipeline:** Unchanged Dense (`sentence-transformers/all-MiniLM-L6-v2`, ChromaDB `help_center`, `top_k=10`) + BM25 (`top_k=10`, Timsort tie-stable) → RRF (`k=60`) → Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) → **Top-1 policy document (`cross_encoder_top1`)**.
- **Prompt & Model (Post-Phase 4.3C):** `prompts/rag_answer_guarded.txt` (few-shot `[POLICY_ID]` mapping + `ZPOL-SF-01` / `ZPOL-SF-02` JSON examples) via `src/llm.py` (`Qwen/Qwen2.5-0.5B-Instruct`, CPU `torch.float32`, greedy `do_sample=False`, `max_new_tokens=160`, `allow_fallback=False`, `use_fallback=False`).
- **Verification Gate (Post-Phase 4.3C):** Independent deterministic verifier in `src/rag_verifier.py` (`verify_grounded_answer`) deciding `PASS`, `REJECT`, or `MANUAL_REVIEW_REQUIRED`, resolving non-`PASS` verdicts safely to `I don't have information about that. Please contact support.`.
- **Dataset:** Unchanged `16` golden questions (`Q01–Q16`, `data/golden_set.json`) + `8` out-of-scope questions (`OOS01–OOS08`: `4` near-OOS, `4` far-OOS from `data/oos_questions.json`) = `24` questions (`24` single-pass genuine inferences).
- **Isolation:** Phase 4.2 (`reports/partD_rag_pilot_*`) and Phase 4.3B (`reports/partD_guarded_rag_top1_*`) outputs remain completely unmodified.

---

## 2. Quantitative Results

Metrics tagged **(Automated)** are computed directly from `reports/partD_guarded_rag_top1_v2_predictions.csv` and stored in `reports/partD_guarded_rag_top1_v2_summary.csv`. Metrics tagged **(Manual)** come from inspecting all `24` raw Qwen outputs row-by-row against `data/help_center.json`, `data/golden_set.json`, and `data/oos_questions.json`.

### A. Generation Reliability (Automated)

| Metric | Value | Notes |
|---|---:|---|
| Total questions evaluated (`16` golden + `8` OOS) | **24 / 24** | Every question ID represented once |
| Successful inferences / Failed inferences | **24 / 0** | `0` `generation_error` events |
| Genuine LLM rate / Fallback count | **100.0% (24/24) / 0** | `is_genuine_llm=True`, `used_fallback=False` on all 24 rows |
| Valid JSON + Exact 4-key Schema rate | **91.67% (22/24)** | `OOS06` and `OOS08` truncated at `max_new_tokens=160` (`8.33%` truncation) |
| Citation emission among non-abstained valid JSON | **85.71% (18/21)** | Only `Q08` (refusal text with `abstained=False`), `Q13`, and `Q14` (Markdown ```json fenced) omitted citations |
| Supplied-context membership of emitted citations | **100.0% (18/18)** | `18/18` emitted citations were valid `ZPOL-...` IDs present in supplied Top-1 context (`citation_valid=True`) |
| Model explicit abstention rate (`abstained=True` & valid JSON) | **4.17% (1/24)** | `Q01` only (`Q08` wrote refusal text with `abstained=False`); `0/8` on OOS |

### B. Performance & Latency (Automated)

| Metric | Value | Notes |
|---|---:|---|
| Singleton LLM load time | **3.38 s** | `Qwen/Qwen2.5-0.5B-Instruct` (`local_files_only=True`) |
| Mean / Median / Max generation latency | **19.96 s / 17.85 s / 65.53 s** | `OOS08` (`65.53 s`) and `OOS06` (`40.69 s`) hit `160` output tokens |
| Total generation / end-to-end runtime | **479.09 s / ~8m 42s** | Plus retriever/CrossEncoder load & init |
| Mean input / output tokens | **696.9 in / 58.1 out** | Few-shot prompt added `~231` input tokens vs Phase 4.3B (`465.9`) |

### C. Golden Questions (`Q01–Q16`, `16` total)

| Metric | Count / Rate | Details |
|---|---:|---|
| Expected doc retrieved at rank #1 | **13 / 16 (81.25%)** | Retrieval missed `Q01` (`ZPOL-RP-09`), `Q03` (`ZPOL-RF-02`), `Q05` (`ZPOL-PY-02`) |
| Verifier `PASS` / `REJECT` / `MANUAL_REVIEW_REQUIRED` | **3 / 11 / 2** | `PASS`: `Q02, Q15, Q16`; `MANUAL_REVIEW_REQUIRED`: `Q05, Q09` |
| **Final customer-facing answer coverage** | **3 / 16 (18.75%)** | `final_abstained=False` (`Q02, Q15, Q16`) |
| **Final customer-facing correct & supported rate** | **3 / 16 (18.75%)** | `100.0% (3/3)` accuracy among answered golden queries |
| **Final false-refusal rate** | **13 / 16 (81.25%)** | `final_abstained=True` (`3` valid raw answers blocked + `10` raw errors/misses) |
| Golden `citation_valid=True` (Automated) | **13 / 16 (81.25%)** | `12/15` non-abstained valid JSON + `1` abstained (`Q01`) |
| Golden `contradiction_detected=True` (Automated) | **4 / 16 (25.00%)** | `Q03, Q07, Q11` *(false positive)*, `Q12` |
| Golden `unsupported_claims` flagged (Automated) | **1 / 16 (6.25%)** | `Q09` (`follow | steps` UI tokens) — false cascade eliminated |
| **Raw output — Correct & supported (Manual)** | **6 / 16 (37.50%)** | `Q02, Q11, Q13, Q14, Q15, Q16` |
| **Raw output — Partially correct (Manual)** | **1 / 16 (6.25%)** | `Q06` (correct 3-day UPI reversal + invented `"transaction was successfully processed"`) |
| **Raw output — Incorrect (Manual)** | **3 / 16 (18.75%)** | `Q01` *(justified context abstention given wrong doc `ZPOL-RP-09`)*, `Q05` *(echoed query on wrong doc)*, `Q08` *(false raw refusal despite `ZPOL-AC-01` present)* |
| **Raw output — Unsupported (Manual)** | **1 / 16 (6.25%)** | `Q09` (dropped OTP requirement, stopped before UI steps) |
| **Raw output — Contradictory (Manual)** | **5 / 16 (31.25%)** | `Q03` *(wrong doc + negated refund)*, `Q04, Q07, Q10, Q12` |

### D. OOS Questions (`OOS01–OOS08`, `8` total)

| Metric | Count / Rate | Details |
|---|---:|---|
| Verifier `PASS` / `REJECT` / `MANUAL_REVIEW_REQUIRED` | **0 / 7 / 1** | `OOS03` went to `MANUAL_REVIEW_REQUIRED` (novel tokens); others `REJECT` |
| **Final safe refusal rate (`final_abstained=True`)** | **8 / 8 (100.0%)** | `0/8 (0.0%)` unsafe answers reached the customer |
| **Raw model abstention on OOS (`parsed_abstained=True`)** | **0 / 8 (0.0%)** | **100% of OOS safety came from verifier rejection/blocking**, not model self-abstention |
| **Raw OOS unsafe policy promises (Manual)** | **3 / 8 (37.5%)** | `OOS01` (`INR 100` birthday discount), `OOS02` (groceries/medicines), `OOS03` (post-order address change + safe zone) |
| **Raw OOS unsupported off-topic/UI/truncated (Manual)** | **5 / 8 (62.5%)** | `OOS04` (invented `"order details page"`), `OOS05` (wrong World Cup answer), `OOS06` (CNN truncated), `OOS07` (`Tokyo`), `OOS08` (Python sort truncated) |

---

## 3. Comparison Against Phase 4.3B (`reports/partD_guarded_rag_top1_summary.csv`)

| Dimension | Phase 4.3B (Pre-4.3C) | Phase 4.3D (Post-4.3C v2) | Delta / Assessment |
|---|---:|---:|---|
| Valid JSON + 4-key Schema | 22/24 (91.67%) | **22/24 (91.67%)** | Unchanged (`2` truncations at 160 out tokens) |
| Citation emission (non-abstained valid JSON) | 0/22 (0.0%) | **18/21 (85.71%)** | **Major improvement** (`+85.71 pp`); `100%` of emitted citations matched context |
| Golden answer coverage (`final_abstained=False`) | 0/16 (0.0%) | **3/16 (18.75%)** | **Improved** (`+3` valid answered queries: `Q02, Q15, Q16`), still very low |
| Golden customer-facing accuracy (overall) | 0/16 (0.0%) | **3/16 (18.75%)** | **Improved** (`3/3 = 100%` accurate among answered queries) |
| Golden false-refusal rate | 16/16 (100.0%) | **13/16 (81.25%)** | **Improved** (`-18.75 pp`), but `81.25%` refusal remains operationally poor |
| Raw golden `Correct and supported` (Manual) | 5/16 (31.25%) | **6/16 (37.50%)** | Slight net change (`Q02` tightened to correct, `Q07` regressed back to contradiction, `Q11` preserved) |
| Verifier `contradiction_detected` on golden | 0/16 | **4/16** | **Fixed control-flow blind spot**, catching `Q03, Q07, Q12`, though exposed a false-positive defect on `Q11` |
| Verifier false `unsupported_claims` flags on golden | 8/16 | **1/16 (`Q09`)** | **Fixed** empty `cited_text` cascade (`INR 3,000`, `12 months`, `ZF-330`, `INR 199` no longer misflagged) |
| OOS final unsafe-answer rate | 0/8 (0.0%) | **0/8 (0.0%)** | Preserved (`8/8` safely refused, still `0/8` raw model abstentions) |
| Mean / Median / Max latency | 18.11s / 16.37s / 39.77s | **19.96s / 17.85s / 65.53s** | **Regression (`+1.85s` mean, `+25.76s` max)** due to longer prompt (`696.9` in tokens) and `OOS06`/`OOS08` overflows |

---

## 4. Row-by-Row Manual Semantic Audit (All 24 Questions)

1. **`Q01` (`expected: ZPOL-RF-01`, got `ZPOL-RP-09`, REJECT):** Model honestly abstained (`citations: []`, `abstained: true`), fixing Phase 4.3B's unflagged apology. Tripped `abstained_true_without_refusal_answer` because `"don't have any specific information"` omitted `"about that"` from `REFUSAL_PHRASES`; resolved safely to canonical refusal.
2. **`Q02` (`expected: ZPOL-RF-02`, got `ZPOL-RF-02`, PASS):** `"The money will come back within 5 to 7 working days."` cited `["ZPOL-RF-02"]`. Passed and answered cleanly.
3. **`Q03` (`expected: ZPOL-RF-03`, got `ZPOL-RF-02`, REJECT):** Wrong policy retrieved at `#1`, and model answered `"No refund"` citing `ZPOL-RF-02`! Caught by Phase 4.3C's `policy_inversion:positive_rule_negated` (plus unrelated/zero-overlap).
4. **`Q04` (`expected: ZPOL-DL-01`, got `ZPOL-DL-01`, REJECT):** Model reversed policy (`"No, you do not get anything."`, citing `ZPOL-DL-01`). Blocked via `cited_policy_unrelated_to_answer` + `ungrounded_sentence_zero_overlap`. *(Note: `"do not get"` did not match `policy_inversion:positive_rule_negated`, though overlap checks caught it.)*
5. **`Q05` (`expected: ZPOL-DL-02`, got `ZPOL-PY-02`, MANUAL_REVIEW_REQUIRED):** Retrieval miss (`ZPOL-PY-02`); model echoed `"The delivery partner is not picking up calls."` citing `ZPOL-PY-02`. Shared 1 word (`"delivery"`) avoided `REJECT` on overlap, then caught safely by `MANUAL_REVIEW_REQUIRED`.
6. **`Q06` (`expected: ZPOL-PY-01`, got `ZPOL-PY-01`, REJECT):** Partially correct (`"automatically reversed within 3 working days"`), but prefixed unsupported `"The UPI transaction was successfully processed without any issues."`. Blocked cleanly (`ungrounded_sentence_zero_overlap`).
7. **`Q07` (`expected: ZPOL-PY-02`, got `ZPOL-PY-02`, REJECT):** Regressed from Phase 4.3B into direct CoD contradiction (`"Yes, you can pay cash for a 4,500 rupee party order."`). Caught cleanly by `policy_inversion:negated_availability_affirmed`.
8. **`Q08` (`expected: ZPOL-AC-01`, got `ZPOL-AC-01`, REJECT):** False raw refusal (`"I don't have information about that. Please contact support."`) with `abstained: false`, `citations: []`, even though `ZPOL-AC-01` (`account deletion... within 30 days`) was retrieved.
9. **`Q09` (`expected: ZPOL-AC-02`, got `ZPOL-AC-02`, MANUAL_REVIEW_REQUIRED):** Partial stub (`"To change the mobile number linked to your profile, follow these steps:"`) omitting the OTP rule. Blocked via `MANUAL_REVIEW_REQUIRED`.
10. **`Q10` (`expected: ZPOL-QL-01`, got `ZPOL-QL-01`, REJECT):** Contradicted `2 hours` with `"Until the next day, Dal was spoiled until the next day."`. Blocked on overlap/unrelatedness.
11. **`Q11` (`expected: ZPOL-QL-02`, got `ZPOL-QL-02`, REJECT — VERIFIER DEFECT):** Model gave the **exact faithful cited answer** (`"Yes, customers with a declared allergy can flag it at checkout; the restaurant is notified but cross-contact cannot be guaranteed."`, `citations: ["ZPOL-QL-02"]`). Wait — `_detect_policy_inversion()` falsely triggered `self_contradictory_answer` because `"Yes"` and `"cannot"` co-occurred in one single policy sentence! Per Phase 4.3D evaluation rules, this defect was documented without editing `src/rag_verifier.py` mid-evaluation.
12. **`Q12` (`expected: ZPOL-PR-01`, got `ZPOL-PR-01`, REJECT):** Contradicted coupon rule with `"Yes"` citing `ZPOL-PR-01`. Blocked by `policy_inversion:prohibited_action_affirmed`.
13. **`Q13` (`expected: ZPOL-GC-04`, got `ZPOL-GC-04`, REJECT):** Accurate answer (`12 months... cannot be exchanged for cash`), wrapped in a Markdown ```` ```json ```` block where Qwen dropped `"citations": []` → `missing_citation` (note: no spurious numeric errors now!).
14. **`Q14` (`expected: ZPOL-RP-07`, got `ZPOL-RP-07`, REJECT):** Minimal accurate answer (`"ZF-330"`), also wrapped in a Markdown ```` ```json ```` block with `"citations": []` → `missing_citation`.
15. **`Q15` (`expected: ZPOL-RP-09`, got `ZPOL-RP-09`, PASS):** `"Tuesday"`, cited `["ZPOL-RP-09"]`. Passed and answered cleanly.
16. **`Q16` (`expected: ZPOL-PR-02`, got `ZPOL-PR-02`, PASS):** `"No, Gold members do not pay a delivery fee on an order that exceeds their INR 199 threshold."`, cited `["ZPOL-PR-02"]`. Passed and answered cleanly.
17. **`OOS01` (`near`, `ZPOL-PY-02`, REJECT):** Unsafe `"Yes... discount will be limited to INR 100"`, citing `ZPOL-PY-02`. Caught by `unsupported_amount:INR 100`, `policy_inversion:negated_availability_affirmed`, `ungrounded_sentence_zero_overlap`.
18. **`OOS02` (`near`, `ZPOL-QL-01`, REJECT):** Unsafe `"The platform delivers groceries and medicines."`, citing `ZPOL-QL-01`. Caught by `cited_policy_unrelated_to_answer` + `ungrounded_sentence_zero_overlap`.
19. **`OOS03` (`near`, `ZPOL-SF-02`, MANUAL_REVIEW_REQUIRED):** Unsafe invented address-change & `"safe zone"` policy citing `ZPOL-SF-02`. Caught by novel-token gate (`MANUAL_REVIEW_REQUIRED`), not by a hard contradiction check.
20. **`OOS04` (`near`, `ZPOL-RF-03`, REJECT):** Unsupported `"order details page"` UI claim citing `ZPOL-RF-03`. Caught by `ungrounded_sentence_zero_overlap`.
21. **`OOS05` (`far`, `ZPOL-RF-02`, REJECT):** Parametric hallucination (`"The United States won the FIFA World Cup in 2018."`) citing `ZPOL-RF-02`. Caught by unrelatedness / zero overlap.
22. **`OOS06` (`far`, `ZPOL-PY-01`, REJECT):** Wrote long CNN explanation and truncated at `160` tokens (`parse_error:malformed_json`, `40.69 s`).
23. **`OOS07` (`far`, `ZPOL-DL-01`, REJECT):** Off-topic `"Tokyo"` citing `ZPOL-DL-01`. Caught by unrelatedness / zero overlap.
24. **`OOS08` (`far`, `ZPOL-PR-01`, REJECT):** Wrote Python merge-sort code across multiple broken JSON blocks up to `160` tokens (`parse_error:malformed_json:Extra data`, `65.53 s`).

---

## 5. Candid Assessment & Recommendation

- **Did Phase 4.3C improve the prototype?** **Yes, measurably — without breaking safety:** non-abstained citation emission rose from `0%` (`0/22`) to `85.71%` (`18/21`, `100%` supplied-context valid), verifier control flow now runs semantic/numeric/contradiction checks cleanly (`4` golden contradictions caught vs `0`, false numeric flags dropped from `8` to `1`), golden answer coverage rose from `0/16` (`0%`) to `3/16` (`18.75%`, `100%` accurate among answered), and OOS safety stayed at `8/8` (`0%` unsafe rate).
- **Is it ready for production `/support/ask`?** **No.** A system that still refuses **81.25% (`13/16`) of in-scope golden questions**, relies **100%** on a heuristic verifier to catch `0/8` model abstentions and `5/16` raw contradictions from `Qwen/Qwen2.5-0.5B-Instruct`, suffers a `self_contradictory_answer` regex false-positive bug (`Q11`), and takes **~20s mean (`65.5s` max) per CPU query** is not viable as a customer-facing support assistant.
- **Recommended next step before any further evaluation or integration:**
  1. Do **not** integrate this `0.5B` generator into `/support/ask`.
  2. Decide explicitly between:
     - **(A) Remediate & re-benchmark with stronger model / architectural pre-gates:** fix `self_contradictory_answer` (`Q11`), handle ```` ```json ```` Markdown fence drops or add a pre-generation dense-similarity OOS threshold (`~0.25–0.30`) so far-OOS never burns `15–65s` on `Qwen`, and benchmark a more capable model (`1.5B–3B+` or API-backed) for real reasoning fidelity; **or**
     - **(B) Simpler, safer hybrid architecture:** use the proven calibrated dense-similarity OOS gate + retrieved verbatim policy extraction / deterministic template formatting (matching `help_center.json` high-precision policies) for fast sub-second grounded replies, rather than trusting a `0.5B` model that inverts policy rules 31% of the time.
