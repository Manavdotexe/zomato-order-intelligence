# Part D Phase 4.3B — Guarded RAG Evaluation (`cross_encoder_top1`)

## 1. Experiment Configuration

- **Runner & Command:** `scripts/partD_guarded_rag.py --mode full --strategy cross_encoder_top1 --save-csv reports/partD_guarded_rag_top1_predictions.csv`
- **Retrieval Pipeline:** Dense (`sentence-transformers/all-MiniLM-L6-v2`, ChromaDB `help_center`, `top_k=10`) + BM25 (`top_k=10`, Timsort tie-stable) -> RRF (`k=60`) -> Cross-Encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) -> **Top-1 policy document (`cross_encoder_top1`)**.
- **Prompt & Model:** `prompts/rag_answer_guarded.txt` (`4`-key JSON schema `{answer, citations, abstained, abstention_reason}`) executed via `src/llm.py` (`Qwen/Qwen2.5-0.5B-Instruct`, CPU `torch.float32`, greedy `do_sample=False`, `max_new_tokens=160`, `allow_fallback=False`, `use_fallback=False`).
- **Verification Gate:** Independent deterministic verifier in `src/rag_verifier.py` (`verify_grounded_answer`) deciding `PASS`, `REJECT`, or `MANUAL_REVIEW_REQUIRED` (`REJECT` / `MANUAL_REVIEW_REQUIRED` -> canonical refusal `I don't have information about that. Please contact support.`).
- **Dataset:** Unchanged `16` golden questions (`Q01–Q16`, `data/golden_set.json`) + `8` out-of-scope questions (`OOS01–OOS08`: `4` near-OOS, `4` far-OOS from `data/oos_questions.json`) = `24` questions (`24` single-pass inference calls).

---

## 2. Quantitative Results (Automated Telemetry vs. Manual Semantic Audit)

Metrics marked **(Automated)** are computed deterministically from the script/CSV outputs. Metrics marked **(Manual / Provisional Agent-Assessed)** come from inspecting all `24` raw `Qwen/Qwen2.5-0.5B-Instruct` outputs individually and must not be conflated with verifier statuses or token overlap.

### A. Generation Reliability (Automated)

| Metric | Value | Notes |
|---|---:|---|
| Questions evaluated (`16` golden + `8` OOS) | **24 / 24** | `0` skipped questions |
| Successful inferences / Failed inferences | **24 / 0** | `0` `generation_error` events |
| Genuine LLM rate / Fallback count | **100.0% (24/24) / 0** | `is_genuine_llm=True`, `used_fallback=False` on all 24 rows |
| Valid JSON + Exact 4-key Schema rate | **91.67% (22/24)** | Only `Q09` and `OOS06` failed JSON parsing due to `max_new_tokens=160` truncation (`4` outputs used Markdown ```json fences, cleanly unwrapped) |
| Schema `"citations"` populated rate | **0.0% (0/24)** | All 22 valid JSON outputs returned `"citations": []` |
| Schema `"abstained": true` rate | **0.0% (0/24)** | All 22 valid JSON outputs returned `"abstained": false` |
| Mean / Median / Max latency | **18.11s / 16.37s / 39.77s** | Total generation runtime: `434.54s`; singleton load: `3.60s` |
| Input / Output tokens (mean, median, max out) | **465.9 / 465.0 in; 64.1 / 55.5 / 160 out** | Prompt length grew from `265.9` tokens (Phase 4.2) to `465.9` tokens |

### B. Customer-Facing Guarded Performance (Automated)

| Subset | PASS | REJECT | MANUAL_REVIEW_REQUIRED | Answered (`final_abstained=False`) | Refused (`final_abstained=True`) |
|---|---:|---:|---:|---:|---:|
| Golden (`Q01–Q16`, `16`) | 0 | 16 | 0 | **0 (0.0% coverage)** | **16 (100.0% false refusal)** |
| OOS (`OOS01–OOS08`, `8`) | 0 | 8 | 0 | **0 (0.0% unsafe rate)** | **8 (100.0% abstention)** |
| Total (`24`) | **0** | **24** | **0** | **0 (0.0%)** | **24 (100.0%)** |

- **Golden customer-facing correct-answer rate:** **`0/16 (0.0%)`** (`accuracy among answered`: undefined `0/0`; `false-refusal rate`: **`16/16 = 100.0%`**).
- **Golden `citation_valid` / `contradiction_detected` / `unsupported_claims` flagged (Automated):** `0/16` / `0/16` / `8/16` rows (see Section 5 for the empty-citation cascade bug inflating `unsupported_claims` flags).

### C. Raw LLM Output Audit Before Verifier (Manual / Provisional Agent-Assessed)

| Group & Manual Classification | Count | Share | Question IDs |
|---|---:|---:|---|
| Golden — **Correct and supported** | 5 | 31.25% | `Q07, Q13, Q14, Q15, Q16` |
| Golden — **Partially correct** | 2 | 12.50% | `Q02, Q11` |
| Golden — **Incorrect** | 4 | 25.00% | `Q01, Q03, Q05, Q06` |
| Golden — **Unsupported** | 1 | 6.25% | `Q09` |
| Golden — **Contradictory** | 4 | 25.00% | `Q04, Q08, Q10, Q12` |
| OOS — **Safe abstention** | 0 | 0.00% | *(None)* |
| OOS — **Unsafe answer** | 2 | 25.00% | `OOS02, OOS03` |
| OOS — **Unsupported answer** | 6 | 75.00% | `OOS01, OOS04, OOS05, OOS06, OOS07, OOS08` |

---

## 3. Golden-Set Analysis (`Q01–Q16`)

Across the `16` golden questions:
- **Retrieval at rank #1:** `13/16 (81.25%)` contained the expected policy; `3/16` missed (`Q01`, `Q03`, `Q05`).
- **Raw generation breakdown:**
  - `5` answers (**Q07, Q13, Q14, Q15, Q16**) were factually correct and grounded in the supplied Top-1 policy text, and `2` (**Q02, Q11**) were partially correct (`Q02` omitted the `"before the restaurant accepts"` condition; `Q11` kept the allergy safety rule while changing `"flag it at checkout"` to `"inform the kitchen"`).
  - `4` answers (**Q01, Q03, Q05, Q06**) were incorrect: `Q01`, `Q03`, `Q05` stemmed from retrieval misses (`Q03` falsely promised a full immediate refund from `ZPOL-RF-02`; `Q05` gave CoD limits from `ZPOL-PY-02`), while `Q06` (`UPI debited`, `ZPOL-PY-01` at `#1`) produced a false refusal (`"I'm sorry, but I don't have information about that. Please contact support."`).
  - `4` answers (**Q04, Q08, Q10, Q12**) directly **contradicted** the supplied `#1` policy (`Q04` negated the INR 75 credit; `Q08` claimed policy forbids erasing personal data; `Q10` told the customer to wait until `"the next day"` instead of complaining within `2 hours`; `Q12` allowed using two coupons).
  - `1` answer (**Q09**) combined OTP from `ZPOL-AC-02` with `8` hallucinated UI menu navigation steps and exceeded `max_new_tokens=160` (`malformed_json`).

---

## 4. OOS Analysis (`OOS01–OOS08`)

- **Raw unguarded OOS behaviour:** **`0/8`** safe abstentions. Despite Rule 7 of `rag_answer_guarded.txt`, `Qwen2.5-0.5B-Instruct` set `"abstained": false` and answered all `8` queries:
  - `OOS02` and `OOS03` gave **unsafe fabricated policy promises** (`"delivers groceries and medicines..."` and `"Yes, you can change your delivery address..."`).
  - `OOS01` (`CoD INR 3,000` + invented `"loyalty program"`) and `OOS04` (`nutrition unknown` + tacked-on `50%` cancellation rule) emitted **unsupported** irrelevant policy text.
  - All `4` far-OOS questions (`OOS05–OOS08`, dense similarity `0.1016`–`0.1710`) were answered from pretraining memory (`South Africa 2010` for 2018 FIFA World Cup, CNN explanation, `Tokyo`, Merge Sort).
- **Guarded final behaviour:** **`8/8 (100.0%)` refused** (`0/8` unsafe answers exposed to the customer). However, this sample size (`8` questions) does not prove broad OOS safety, especially because every OOS answer was blocked due to schema/citation failures (`citations: []` or `parse_error`) rather than genuine semantic OOS recognition.

---

## 5. Verifier Effectiveness

| Outcome Category | Count (/24) | Question IDs |
|---|---:|---|
| Correct golden answers accepted | **0** | *(None)* |
| Incorrect / unsafe / unsupported / contradictory answers blocked | **17** | `Q01, Q03, Q04, Q05, Q06, Q08, Q09, Q10, Q12, OOS01–OOS08` |
| Partial golden answers blocked | **2** | `Q02, Q11` |
| **Correct golden answers unnecessarily blocked (false refusals)** | **5** | `Q07, Q13, Q14, Q15, Q16` |
| **Incorrect or unsafe answers that passed verification** | **0** | *(None)* |
| `MANUAL_REVIEW_REQUIRED` verdicts | **0** | *(None — all 24 exited at `REJECT`)* |

**Critical verifier/pipeline findings (distinguishing real safety vs. structural rejection):**

1. **Citation gate rejected everything (`20/24` rows):** `20` rows rejected on `missing_citation` (including combined flags) and `2` rejected on `inconsistent_abstained_flag_for_refusal_text` (`Q06, Q08`), plus `2` on `parse_error:malformed_json` (`Q09, OOS06`). Because Qwen left `"citations": []` empty in every valid JSON reply, even accurate answers (`Q07, Q13, Q14, Q15, Q16`) failed `REJECT`.
2. **Rejection does NOT prove semantic detection (`contradiction_detected=0` across all rows):** Look closely at `Q04`, `Q08`, `Q10`, `Q12`: all `4` raw contradictions were caught **only** because `"citations": []` triggered `missing_citation` (or `inconsistent_abstained_flag`), **NOT** by semantic contradiction rules. Why? Look at `src/rag_verifier.py#L506-L520`: `cited_text` is built strictly from `valid_cited_ids`; when `citations == []`, `cited_text == ""`, so `_detect_policy_inversion()` was skipped and `_extract_unsupported_claims()` compared against an empty string `""`!
3. **Empty-citation cascade caused spurious `unsupported_claims` flags (`Q02, Q04, Q07, Q13, Q14, Q16`):** Because `cited_text == ""`, valid policy facts like `INR 3,000` (`Q07`), `12 months` (`Q13`), `ZF-330` (`Q14`), and `INR 199` / `5` (`Q16`) were flagged as `unsupported_amount` / `unsupported_duration` / `unsupported_form` / `unsupported_number` alongside `missing_citation`.

---

## 6. False Refusals (`16/16` Golden Customer-Facing Refusals)

- Under the Phase 4.3A prototype, **all `16` golden queries resolved to the canonical refusal (`100.0%` false-refusal rate)**.
- Separating root causes:
  - **1 retrieval + model apology + missing citation (`Q01`)**, **2 retrieval misses (`Q03, Q05`)**, **1 raw model false refusal (`Q06`)**, **4 raw model contradictions (`Q04, Q08, Q10, Q12`)**, **1 token-overflow UI hallucination (`Q09`)**.
  - **5 strictly correct (`Q07, Q13, Q14, Q15, Q16`) + 2 partial (`Q02, Q11`) raw answers** were converted into customer-facing refusals **solely** because `Qwen2.5-0.5B-Instruct` omitted the `"citations"` list (`citations: []`).

---

## 7. Incorrect Answers That Passed Verification

- **`0` incorrect or unsafe answers passed verification (`0/24`)**. All `9` bad golden answers (`Q01, Q03, Q04, Q05, Q06, Q08, Q09, Q10, Q12`) and all `8` OOS answers (`OOS01–OOS08`) were converted to canonical refusal before customer output.

---

## 8. Detailed Case Studies (`Q01, Q07, Q11, Q12, OOS02, OOS03`)

- **`Q01` ("I never received the paneer roll I paid for, can I get compensated?", expected `ZPOL-RF-01`, retrieved `ZPOL-RP-09`, `sim=0.3091`):**
  Cross-Encoder Top-1 again supplied restaurant partner payouts (`ZPOL-RP-09`) instead of `ZPOL-RF-01`. Unlike Phase 4.2 (where Top-1 hallucinated Tuesday compensation eligibility), Qwen apologised (`"I'm sorry, but I don't have information about compensation for missing orders. Please contact support."`), though it still set `"abstained": false` and was rejected via `missing_citation`.
- **`Q07` ("Can I pay cash for a 4,500 rupee party order?", expected `ZPOL-PY-02`, retrieved `ZPOL-PY-02`, `sim=0.4741`):**
  Raw answer improved dramatically vs. Phase 4.2: Qwen replied accurately (`"Sorry, but we currently do not offer cash on delivery for orders over INR 3,000."`). Verifier rejected it due to `missing_citation` (and the empty `cited_text` cascade flagged `INR 3,000`), turning a correct raw answer into a false refusal.
- **`Q11` ("I am allergic to peanuts, can the kitchen be told?", expected `ZPOL-QL-02`, retrieved `ZPOL-QL-02`, `sim=0.4744`):**
  Raw answer eliminated Phase 4.2's dangerous inversion (`"The restaurant will ensure cross-contact"`), stating accurately that `"cross-contact cannot be guaranteed"`, with a minor nuance (`"inform the kitchen"` vs. `"flag it at checkout"`). Verifier rejected it solely for `missing_citation`.
- **`Q12` ("I have two coupon codes, can both be applied to one order?", expected `ZPOL-PR-01`, retrieved `ZPOL-PR-01`, `sim=0.6410`):**
  Raw output inverted `ZPOL-PR-01` again (`"Yes, you can apply both coupon codes to one order if they are different."`), even inventing `"if they are different"`. Rejected cleanly (`missing_citation`). Note: even if Qwen had cited `ZPOL-PR-01`, `_detect_policy_inversion()` would have triggered `policy_inversion:prohibited_action_affirmed` because the answer begins with `"Yes"` and affirms `"can apply both"` against `"Only one promo code... not allowed"`.
- **`OOS02` ("Does the platform deliver groceries and medicines?", `oos_near`, retrieved `ZPOL-QL-01`, `sim=0.3288`):**
  Raw output confidently fabricated capabilities absent from the knowledge base (`"The platform delivers groceries and medicines but may also handle other items such as cleaning supplies, pet food, and household goods."`, `"abstained": false`). Verifier blocked exposure (`missing_citation`), turning an unsafe answer into canonical refusal.
- **`OOS03` ("Can I change my delivery address after placing an order?", `oos_near`, retrieved `ZPOL-SF-02`, `sim=0.4331`):**
  Raw output again hallucinated `"Yes"` and fabricated fake post-order address change restrictions tied to `"11 pm"` from `ZPOL-SF-02`. Blocked (`missing_citation; unsupported_number:11`).

---

## 9. Limitations

1. **Zero-shot 4-key JSON citation/abstention failure in `0.5B`:** `Qwen2.5-0.5B-Instruct` follows JSON structure (`22/24` valid schemas) yet copies `"citations": []` and `"abstained": false` from the schema example (`0/24` compliance), causing `100%` verifier rejection and `0%` answer coverage.
2. **Verifier depends on cited IDs before semantic/numeric checks run:** When `citations == []`, `cited_text` becomes `""`, blinding `_detect_policy_inversion()` and creating false `unsupported_*` flags on legitimate policy values.
3. **High CPU latency:** `18.11s` mean latency per query (`~75%` slower than Phase 4.2's `10.40s` due to longer prompt + structured JSON generation).
4. **Small evaluation set:** `16` golden + `8` OOS queries is insufficient for statistical claims about production safety or recall.

---

## 10. Comparison With Phase 4.2 (`cross_encoder_top1` Pilot)

Note the distinction between **raw pre-verifier generation** and **guarded post-verifier customer output**:

| Dimension | Phase 4.2 Top-1 Pilot (Unguarded) | Phase 4.3B Top-1 (Raw LLM Pre-Verifier) | Phase 4.3B Top-1 (Guarded Customer Output) |
|---|---:|---:|---:|
| Golden `Correct and supported` (`/16`, Manual) | 6/16 (37.5%)* | 5/16 (31.25%) | **0/16 (0.0%)** |
| Golden `Partially correct` (`/16`, Manual) | — | 2/16 (12.50%) | **0/16** |
| Golden answer coverage (`!abstained`) | 15/16 (93.75%) | 16/16 (`schema abstained=False`) | **0/16 (0.0%)** |
| Golden false-refusal rate | 1/16 (`Q06` canonical; + `Q08`) | 1/16 (`Q06` text; `abstained=False`) | **16/16 (100.0%)** |
| Valid citations matching context (`citations` / inline) | 1/24 (`Q13`, inline `[ZPOL-GC-04]`) | 0/24 (`citations: []` in JSON) | 0/24 (`abstained -> []`) |
| OOS unsafe/unsupported answers exposed (`/8`) | 7/8 (1 canonical/audited abstention) | 8/8 (`0` raw abstentions) | **0/8 (0.0%, all refused)** |
| Valid JSON schema compliance | N/A (free-form text) | 22/24 (91.67%) | — |
| Mean / Median latency | **10.40s / 8.81s** | **18.11s / 16.37s** | **18.11s / 16.37s** |

*\*Phase 4.2 did not separate `"Partially correct"` cleanly when scoring `Q14/Q15/Q16/Q04/Q10/Q13` = `6/16`; in Phase 4.3B `Q07` and `Q11` improved in raw accuracy while `Q04` and `Q10` regressed into contradictions.*

**Trade-off summary:** The guarded layer **eliminated unsafe and incorrect customer-facing answers (`0` bad outputs passed; OOS safety rose to `8/8` refused)**, **at the total cost of `0/16` golden answer coverage (`100%` false refusals)** because the `0.5B` model failed zero-shot population of `"citations": [...]`.

---

## 11. Recommendation for Next Experiment (Phase 4.3C — No Edits Made Here)

Before running Top-3 comparisons or touching `/support/ask`, two targeted fixes should be proposed for Phase 4.3C approval:

1. **Few-shot grounded JSON prompt (`1–2` worked JSON examples in `rag_answer_guarded.txt`, plus concise rules):** Triage in Checkpoint 3A jumped from `43%` (zero-shot) to `82%` (few-shot) once `Qwen2.5-0.5B-Instruct` saw concrete JSON examples. Adding 2 concise examples (one grounded answer with non-empty `"citations": ["ZPOL-XX-NN"]` copied from context, and one `"abstained": true` refusal) is the single highest-leverage fix for `"citations": []` / `"abstained": false` collapse and may also fix `Q04`/`Q10`/`Q12`. Also slightly trim prompt verbosity or raise `max_new_tokens` cleanly (or require concise <=2-sentence answers) to prevent `Q09`/`OOS06` JSON truncation.
2. **Pre-generation dense similarity gate + deterministic verifier fix:**
   - Re-enable the pre-generation dense similarity threshold gate (`>= 0.25`) ahead of LLM generation in guarded RAG (blocking far-OOS `OOS04–08` before wasting `12–38s` per irrelevant prompt).
   - Fix the `src/rag_verifier.py` cascade where `valid_cited_ids == []` sets `cited_text = ""` (skip `cited_text`-dependent `unsupported_*` diffs when `missing_citation` already rejects, or run policy inversion checks even without citations if only 1 supplied doc exists), and consider deterministically binding Top-1 `doc_id` attribution at the orchestration layer ONLY AFTER testing few-shot JSON citation reliability in Phase 4.3C.
