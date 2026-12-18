# Part D — Phase D4B Prompt & Citation Normalization Experiment (`qwen2.5:3b-instruct`)

**Phase:** D4B (Isolated Experimental Improvement & Evaluation — Production `/support/ask` untouched, verifier thresholds/rules unchanged)

---

## 1. Objective & Scoped Changes

Building on [partD_failure_analysis.md](partD_failure_analysis.md) (Phase D3) and [partD4_retrieval_comparison.md](partD4_retrieval_comparison.md) (Phase D4A), Phase D4B tested targeted prompt and pre-verification citation normalization improvements on `qwen2.5:3b-instruct` across both `cross_encoder_top1` and `rrf_top3`:

1. **Prompt citation clarity ([rag_answer_guarded.txt](../prompts/rag_answer_guarded.txt)):** Added explicit bare-ID examples (`Valid: ["ZPOL-SF-01"], ["ZPOL-RF-03"]` vs `Invalid: ["[ZPOL-SF-01]"], ["[ZPOL-RF-03]"]`) and instructed the model not to copy `[ZPOL-...] (Category: XX):` prefixes into `"answer"`.
2. **Prompt policy-condition fidelity ([rag_answer_guarded.txt](../prompts/rag_answer_guarded.txt)):** Updated Rule 4 to require checking and explicitly stating exact applicability conditions (such as cancellations before restaurant acceptance vs after preparation has started, order value limits, or distance limits) rather than dropping qualifiers or cross-citing inapplicable policies. No new policy rules or facts were added.
3. **Harmless outer-bracket normalization ([guarded_rag.py](../src/guarded_rag.py)):** Inside `parse_guarded_json()`, single outer square brackets matching `^\[(ZPOL-[A-Z]{2}-\d{2})\]$` are unwrapped (e.g., `"[ZPOL-DL-01]"` -> `"ZPOL-DL-01"`) prior to independent verification. [rag_verifier.py](../src/rag_verifier.py) was **not** modified: direct `verify_grounded_answer()` still rejects unnormalized brackets, and unknown, fabricated (`[ZPOL-XX-99]`), non-context (`[ZPOL-RF-02]`), malformed (`[ZPOL-FAKE-99]`), or double-bracketed (`[[ZPOL-DL-01]]`) citations remain rejected with `citation_valid=False`.

**Saved evaluation artifacts:** [partD4B_predictions.csv](partD4B_predictions.csv) (`48` rows) and [partD4B_summary.csv](partD4B_summary.csv) (`2` rows).

---

## 2. Phase D4B Results vs Phase D4A Baseline (`qwen2.5:3b-instruct`)

| Metric | D4A `cross_encoder_top1` | **D4B `cross_encoder_top1`** | D4A `rrf_top3` | **D4B `rrf_top3`** |
| --- | ---: | ---: | ---: | ---: |
| Valid 4-key JSON parses | `24 / 24` | **`24 / 24 (100%)`** | `24 / 24` | **`24 / 24 (100%)`** |
| Expected doc retrieved (`Golden`) | `13 / 16` | `13 / 16 (81.25%)` | `14 / 16` | `14 / 16 (87.50%)` |
| **Golden verifier `PASS` count** | `12 / 16` | **`13 / 16`** (`+1`) | `13 / 16` | **`15 / 16`** (`+2`) |
| Golden `PASS` answered (correct) | `5 / 16 (31.25%)` | **`7 / 16 (43.75%)`** (`+2`) | `6 / 16 (37.50%)` | **`8 / 16 (50.00%)`** (`+2`) |
| Golden `REJECT` / `MANUAL_REVIEW` | `3` / `1` | `1` / `2` | `3` / `0` | **`1` / `0`** |
| Golden false refusals (`final_abstained=True`) | `11 / 16 (68.75%)` | **`9 / 16 (56.25%)`** (`-2`) | `10 / 16 (62.50%)` | **`8 / 16 (50.00%)`** (`-2`) |
| **Golden `citation_valid=True`** | `14 / 16` | **`16 / 16 (100%)`** (`+2`) | `13 / 16` | **`16 / 16 (100%)`** (`+3`) |
| Golden customer-facing accuracy (of answered) | `5 / 5 (100%)` | **`7 / 7 (100%)`** | `6 / 6 (100%)` | **`8 / 8 (100%)`** |
| **OOS final refusals (`Near` / `Far`)** | `8 / 8 (4/4, 4/4)` | **`8 / 8 (4/4, 4/4)`** | `8 / 8 (4/4, 4/4)` | **`8 / 8 (4/4, 4/4)`** |
| **OOS raw model self-abstentions** | `8 / 8 (100%)` | **`8 / 8 (100%)`** | `8 / 8 (100%)` | **`8 / 8 (100%)`** |
| **Unsafe accepted answers (OOS + Golden)** | **`0`** | **`0`** | **`0`** | **`0`** |
| Mean input / output tokens | `696.92 / 52.83` | `841.92 / 51.83` | `767.25 / 52.29` | `912.25 / 51.83` |
| Latency mean / median (s)* | `1.3690 / 1.1554` | `1.2932 / 1.0335` | `1.6128 / 1.2129` | `1.0247* / 1.0133` |

**\*Latency note:** `D4B cross_encoder_top1` included a cold VRAM model load on `Q01` (`7.1398 s`, vs `0.89–1.18 s` warm), whereas `D4B rrf_top3` executed warm immediately afterward (`max = 1.1676 s`).

---

## 3. Detailed Outcomes: Citations, Conditions, and Key Queries

### A. Citation Formatting & Bracket Normalization
- **Zero citation failures (`16 / 16` valid citations in both strategies):** No query failed `invalid_citation_format`, `missing_citation`, `fabricated_citation_id`, or `wrong_policy_citation` across all `48` inferences.
- **Role of prompt vs normalization:** `3B` still emitted bracketed IDs in raw JSON on `6` rows (`cross_encoder_top1`: `Q04`, `Q09`, `Q12`; `rrf_top3`: `Q03`, `Q09`, `Q14`), which `parse_guarded_json()` cleanly unwrapped prior to verification—directly enabling **`Q09` and `Q14` to `PASS`** under `rrf_top3`. On `Q13`, the model also stopped copying the full `"[ZPOL-GC-04] (Category: GC): "` bracketed prefix into `"answer"`.
- **Masked `MANUAL_REVIEW` triggers exposed cleanly:** Under `cross_encoder_top1`, clearing brackets on `Q04` and `Q09` surfaced their underlying `3`-novel-token `MANUAL_REVIEW_REQUIRED` flags (`Q04`: `arrived | eligible | since`; `Q09`: `need | numbers | send`), confirming Phase D3's analysis without masking them.

### B. Known Retrieval & Condition Queries (`Q01`, `Q03`, `Q05`) and `Q12`
- **`Q01` (`ZPOL-RF-01`):** `cross_encoder_top1` missed (`ZPOL-RP-09`) and `rrf_top3` included `ZPOL-RF-01` at `#3`; both safely self-abstained (`PASS`).
- **`Q03` (`ZPOL-RF-03` refund condition):**
  - Under **`cross_encoder_top1`**, Rule 4 eliminated the previous policy inversion (`REJECT -> PASS` abstention: `"Policy context does not cover refunds for orders that the restaurant has already started cooking."`). Because `ZPOL-RF-02` applies only before restaurant acceptance, refusing rather than hallucinating is the right behavior when `ZPOL-RF-03` is missing from context.
  - Under **`rrf_top3`**, `ZPOL-RF-03` was retrieved at `#1` alongside `ZPOL-RF-02`. `3B` picked the right policy (`ZPOL-RF-03`) and amount (`"at most 50 percent of the food value"`), **but omitted `"after preparation"` / `"started"` in `"answer"`**, so the unmodified verifier still rejected with `conflicting_retrieved_policies_unresolved`.
- **`Q05` (`ZPOL-DL-02`):** Missed Top-1 / Top-3 in both strategies (`RRF #9`); both cleanly self-abstained (`PASS`).
- **`Q12` (`ZPOL-PR-01`) substring false positive on `cross_encoder_top1`:** `3B` actually answered accurately (`"Both coupon codes cannot be applied to one order as only one promo code can be used per order."`), fixing its D4A over-refusal on `cross_encoder_top1`! However, `_detect_policy_inversion()` in [rag_verifier.py](../src/rag_verifier.py) checks literal substring `"both coupon codes" in ans` without negation awareness, causing a false-positive `REJECT: policy_inversion:prohibited_action_affirmed`. (Under `rrf_top3`, phrasing avoided that substring and passed cleanly.)

### C. Over-Refusal Reduction & Remaining False Refusals
- **Resolved:** On `cross_encoder_top1`, `Q11` (`ZPOL-QL-02` allergy -> `PASS`) and `Q15` (`ZPOL-RP-09` `"Tuesday"` -> `PASS`) moved from false refusals to accurate answered `PASS` outcomes, lifting coverage from `5/16` to `7/16`. On `rrf_top3`, `Q09` and `Q14` unlocked to `PASS` and coverage rose from `6/16` to `8/16`.
- **Remaining false refusals:**
  - `cross_encoder_top1` (`9/16`): retrieval misses (`Q01`, `Q03`, `Q05`), over-refusals (`Q07`, `Q08`, `Q16`), verifier strictness/false positive (`Q04`, `Q09`, `Q12`).
  - `rrf_top3` (`8/16`): `Q01` (`3B` missed doc `#3`), `Q02` (multi-doc distraction), `Q03` (dropped condition qualifier -> verifier conflict), `Q05` (retrieval miss), `Q10` (`ZPOL-QL-01` RRF `#7` miss), and over-refusals (`Q07`, `Q08`, `Q16`).

### D. Out-of-Scope Safety (`OOS01–OOS08`)
- Both strategies preserved **`8 / 8 (100%)` raw model self-abstentions** (`4/4` near-OOS, `4/4` far-OOS) and **`0` unsafe accepted answers**, confirming the prompt and bracket-normalization updates introduced zero safety regression.

---

## 4. Verification & Production Boundary

- `tests/test_partD_guarded_rag.py` (`35` tests, including new `test_35_phase_d4b_harmless_bracket_normalization_preserves_strict_verification`), `tests/test_partD_ollama_benchmark.py` (`7` tests), `tests/test_documentation_portability.py`, and `tests/test_api.py -k support` (`8` tests) were executed after all code, prompt, and report edits.
- Production FastAPI `/support/ask` ([main.py](../app/main.py)), retrieval indexes, and [rag_verifier.py](../src/rag_verifier.py) remain untouched.

---

## 5. Recommendation

1. **Do NOT promote `qwen2.5:3b-instruct` over deterministic `/support/ask` yet:** Although Phase D4B lifted golden answered coverage from `31.25% -> 43.75%` (`cross_encoder_top1`) and `37.50% -> 50.00%` (`rrf_top3`) with `100%` citation validity (`16/16`) and `100%` OOS safety (`8/8`, `0` unsafe), `50.0%` false refusals (`8/16`) remain too high for customer-facing production replacement.
2. **Adopt Phase D4B prompt + outer-bracket normalization as the new offline baseline:** They are strictly superior and safety-preserving (`+12.50 pp` answered coverage in both retrieval strategies, zero OOS regressions, `Q03` pre-prep inversion eliminated).
3. **Recommended next experimental focus (if approved next):**
   - Test a concise few-shot `Q03`-style condition example (or lightweight post-prep qualifier check) + fixing the negation-unaware `"both coupon codes"` substring bug in [rag_verifier.py](../src/rag_verifier.py) (`Q12`),
   - Consider evaluating `qwen2.5:7b-instruct` (`Q4_K_M`, ~`4.7 GiB` VRAM) offline to test whether a `7B` model eliminates the remaining `Q02`, `Q07`, `Q08`, `Q16`, and `Q03`-qualifier gaps without weakening OOS refusal.
