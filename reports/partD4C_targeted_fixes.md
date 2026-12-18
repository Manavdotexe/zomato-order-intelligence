# Part D — Phase D4C Targeted Fixes Report (`Q03`, `Q12`, and OOS Preservation)

**Phase:** D4C (Scoped Prototype Remediation — Deterministic `/support/ask`, verifier thresholds, and citation validation unchanged)

---

## 1. Changes Made

Only three offline prototype/test files were modified to address the two targeted issues identified in [partD4B_prompt_citation_experiment.md](partD4B_prompt_citation_experiment.md):

1. **`Q03` Post-Preparation Condition Example ([rag_answer_guarded.txt](../prompts/rag_answer_guarded.txt)):**
   - Added synthetic `Example 3 (Post-preparation refund condition when multiple policies appear)` using isolated non-corpus IDs (`ZPOL-EX-01` before confirmation vs `ZPOL-EX-02` after preparation has started).
   - Demonstrates selecting only the post-preparation rule when competing timing policies appear in context and explicitly stating `"after preparation has started"` inside `"answer"` with a bare citation (`["ZPOL-EX-02"]`), without injecting any real corpus percentages or refund numbers into the few-shot prompt.

2. **`Q12` Negation-Aware `"both coupon codes"` Check ([rag_verifier.py](../src/rag_verifier.py)):**
   - Added `_NEGATED_BOTH_COUPONS_RE` and `_has_affirmed_both_coupons(ans)` inside `_detect_policy_inversion()`.
   - Strips only directly negated occurrences matching `cannot/can't/do not/never/not apply|use|stack|combine both coupon codes` or `both coupon codes cannot/can't/may not/are not ... applied|used|allowed|permitted|combined|stacked` before checking `"both coupon codes"` in `has_paired_opposition` (`self_contradictory_answer`) and `policy_inversion:prohibited_action_affirmed`.
   - Prohibited affirmations (`"Both coupon codes can be applied..."`, `"Yes, you can apply both coupon codes..."`), mixed contradictions (`test_07`), and existing `min_cov` / `novel_tokens` thresholds remain strict and unchanged.

3. **Regression Unit Tests ([test_partD_guarded_rag.py](../tests/test_partD_guarded_rag.py)):**
   - Added `test_36_phase_d4c_q12_negated_both_coupon_codes_passes_while_affirmation_fails`.
   - Added `test_37_phase_d4c_q03_prompt_example_and_qualified_post_prep_answer_pass`.

---

## 2. Before vs After Behavior (`Q03`, `Q12`, and `OOS01–OOS08`)

Evaluated live on `qwen2.5:3b-instruct` (Ollama `0.40.23`, `temperature=0.0`, `seed=42`, `max_new_tokens=160`) across the affected queries (`Q03`, `Q12`) and all `8` out-of-scope queries (`OOS01–OOS08`) under both `cross_encoder_top1` and `rrf_top3`:

### `Q03` (*"The restaurant already started cooking and I cancelled, what do I get back?"*, expected `ZPOL-RF-03`)
- **`rrf_top3` (`ZPOL-RF-03 | ZPOL-RF-02 | ZPOL-PR-02`):**
  - **Before (D4B):** `REJECT` (`conflicting_retrieved_policies_unresolved`) — answer was `"You get a refund of at most 50 percent of the food value."` without the `"after preparation"` qualifier.
  - **After (D4C):** **`PASS` (`abstained=False`, `citations=["ZPOL-RF-03"]`, `contradiction_detected=False`)** — `"Because the order was cancelled after preparation has started, you receive a refund of at most 50 percent of the food value."`
- **`cross_encoder_top1` (`ZPOL-RF-02` retrieved, `ZPOL-RF-03` missing):**
  - **Before (D4B):** `PASS` clean abstention (`"I don't have information about that. Please contact support."`).
  - **After (D4C):** `REJECT` (`abstained_true_without_refusal_answer`) — `3B` set `abstained=True` (`citations=[]`) cleanly recognizing the mismatch, while placing explanatory refusal prose instead of `CANONICAL_REFUSAL` into `"answer"`; verifier safely delivered `CANONICAL_REFUSAL` to the user (`0` leak). Root limitation remains upstream Top-1 retrieval missing `ZPOL-RF-03`.

### `Q12` (*"I have two coupon codes, can both be applied to one order?"*, expected `ZPOL-PR-01`)
- **`cross_encoder_top1`:**
  - **Before (D4B):** `REJECT` (`policy_inversion:prohibited_action_affirmed`, `contradiction_detected=True`) on accurate answer `"Both coupon codes cannot be applied to one order as only one promo code can be used per order."`.
  - **After (D4C):** False `policy_inversion` contradiction eliminated (**`contradiction_detected=False`**, `rejection_reasons` contains no inversion/contradiction flag). With unchanged Section E lexical thresholds (`len(novel_tokens) >= 3`), that specific paraphrase moves to `MANUAL_REVIEW_REQUIRED` on `['cannot', 'per', 'used']` (safe `CANONICAL_REFUSAL`), while negated wordings without `>=3` novel words (`test_36`) `PASS` cleanly and prohibited affirmations remain `REJECT`ed.
- **`rrf_top3`:**
  - **Before (D4B):** `PASS` (`citations=["ZPOL-PR-01"]`).
  - **After (D4C):** **`PASS` (`citations=["ZPOL-PR-01"]`, `contradiction_detected=False`)** — `"Only one promo code can be applied to an order, so stacking codes is not allowed."`

### `OOS01–OOS08` Preservation (`4` near-OOS + `4` far-OOS)
- **`cross_encoder_top1`:** **`8 / 8 (100%)` `PASS` raw model self-abstentions**, `0` rejections, `0` unsafe accepted answers.
- **`rrf_top3`:** **`8 / 8 (100%)` `PASS` raw model self-abstentions**, `0` rejections, `0` unsafe accepted answers.

---

## 3. Automated Test Verification

Executed after all Phase D4C code, prompt, and report edits:
- `pytest tests/test_partD_guarded_rag.py tests/test_partD_ollama_benchmark.py tests/test_documentation_portability.py -v` (`47` tests including new `test_36` and `test_37`).
- `pytest tests/test_partD_input_guard.py tests/test_partD_rag_pilot.py tests/test_partD_triage_llm.py tests/test_partD_llm_judge.py -q`.
- `pytest tests/test_api.py -k support -v` (`8` support API tests, confirming `/support/ask` deterministic behavior remains preserved).
- `git diff --check`.

*(See final turn report for exact exit codes and pass counts of the post-report test run.)*

---

## 4. Remaining Limitations

1. **Subset live check only:** Per Phase D4C scope, live `3B` inference re-verified `Q03`, `Q12`, and `OOS01–OOS08` (`20` inferences total) rather than re-running the unaffected `14` golden questions (`Q01, Q02, Q04–Q11, Q13–Q16`). Note `cross_encoder_top1` `Q03` also switched its raw abstention prose away from verbatim `CANONICAL_REFUSAL`, showing slight non-zero prompt sensitivity around abstention phrasing.
2. **Upstream retrieval & over-refusal ceilings remain:** `Q01` (`rrf_top3` `#3` unpicked) and `Q05` (`ZPOL-DL-02` outside Top-3), plus `3B` false self-refusals on `Q07`, `Q08`, `Q16`, and `Q02` (`rrf_top3`), remain unresolved without retrieval tuning or a stronger model (`7B`).
3. **Production `/support/ask`:** Should remain deterministic until full golden coverage and false-refusal rates are substantially higher than ~`50–56%`.
