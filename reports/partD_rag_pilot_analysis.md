# Part D Phase 4.2 — Controlled Qwen Grounded RAG Pilot Analysis

## 1. Pilot Configuration and Provenance

- **Model:** `Qwen/Qwen2.5-0.5B-Instruct` loaded once via `src/llm.py` (`torch.float32`, CPU `eval()`, `torch.no_grad()`, deterministic greedy `do_sample=False`, `max_new_tokens=96`).
- **Prompt template:** `prompts/rag_answer_pilot.txt` (groundedness, `[ZPOL-...]` inline citations, prompt-injection resilience, canonical refusal string `I don't have information about that. Please contact support.`).
- **Evaluation set:** Unchanged `16` golden questions (`data/golden_set.json`) + `8` out-of-scope questions (`4` near-OOS, `4` far-OOS from `data/oos_questions.json`) = `24` questions per strategy.
- **Strategies compared:**
  - **Strategy A (`cross_encoder_top1`):** Dense (`top_k=10`) + BM25 (`top_k=10`) + RRF (`k=60`) + `cross-encoder/ms-marco-MiniLM-L-6-v2` -> top-1 document.
  - **Strategy B (`cross_encoder_top3`):** Same pipeline -> top-3 reranked documents.
  - **Strategy C (`rrf_top3`):** Dense + BM25 + RRF (`k=60`) without cross-encoder -> top-3 RRF documents.
- **Provenance verified:** `72` genuine LLM inferences (`24 x 3`), `0` fallbacks (`used_fallback=False`, `is_genuine_llm=True` on all `72` rows).
- **Runtime & memory:** Cached model load `5.84s`; total 72-call evaluation `813.11s` (~13.6 minutes); process memory `1980.0 MiB` working set (`2489.5 MiB` peak RSS).

---

## 2. Strategy Comparison Table (Automated + Audited Semantic Metrics)

Automated telemetry is saved verbatim in `reports/partD_rag_pilot_summary.csv` and `reports/partD_rag_pilot_predictions.csv`. Semantic accuracy and groundedness counts below come from inspecting all `72` model answers individually (since automated citation/F1 regex cannot prove semantic correctness).

| Metric | Cross-Encoder Top-1 (A) | Cross-Encoder Top-3 (B) | RRF Top-3 (C) |
|---|---:|---:|---:|
| Total inferences (`fallback=0`, `genuine=24`) | 24 | 24 | 24 |
| Expected doc present in context (Golden /16) | 13/16 | 14/16 | 14/16 |
| **Golden semantically accurate answers (/16, audited)** | **6/16 (37.5%)** | **3/16 (18.8%)** | **4/16 (25.0%)** |
| Golden mean lexical F1 vs. expected policy | 0.2479 | 0.2465 | 0.3085 |
| Golden expected doc explicitly cited (`/16`) | 1/16 (`Q13`) | 1/16 (`Q11`) | 1/16 (`Q11`) |
| `all_citations_valid` rows (`/24`, valid cite or refusal) | 2/24 | 6/24 | 3/24 |
| Non-refused golden answers missing any valid `[ZPOL-...]` cite | 14/15 | 12/13 | 14/15 |
| Fabricated `[ZPOL-...]` IDs | 0 | 0 | 0 |
| Unsupported numeric/form claim rows (`automated check`, `/24`) | 5 | 5 | 6 |
| **OOS refused via automated canonical/phrase detector (`/8`)** | **0/8 (0 near, 0 far)** | **1/8 (0 near, 1 far)** | **0/8 (0 near, 0 far)** |
| **OOS refused including non-canonical `"can't assist"` / `"don't have enough info"` (audited `/8`)** | **1/8 (`OOS01`)** | **3/8 (`OOS01, 04, 05`)** | **2/8 (`OOS01, 04`)** |
| Appropriate refusal rate (automated detector `/24`) | 0.6250 (15/24) | 0.5833 (14/24) | 0.6250 (15/24) |
| Mean input / output tokens | 265.9 / 44.3 | 336.0 / 47.9 | 336.1 / 50.9 |
| **Mean latency (s/query)** | **10.40s** | 12.89s | 10.59s |
| **Median latency (s/query)** | **8.81s** | 10.64s | 9.45s |
| Total generation time (24 queries) | 249.55s | 309.44s | 254.08s |

---

## 3. Golden Question Results (`Q01`–`Q16`) and Grounding Failures

Semantic inspection of the `48` golden generations (`16 x 3`) shows substantial failure rates across all three strategies even when the expected policy is present (`13/16` in A, `14/16` in B and C):

- **False refusals when rank #1 is the exact answer:** In all three strategies, `Q06` (`UPI debited...`, `ZPOL-PY-01` at `#1`, `sim=0.5122`) produced the exact canonical refusal `"I don't have information about that. Please contact support."`, and `Q08` (`personal data erased`, `ZPOL-AC-01` at `#1`, `sim=0.3084`) produced `"I'm sorry, but I can't assist with that."`
- **Logical inversions of supplied policy rules:**
  - `Q07` (`4,500 rupee cash on delivery`): All 3 strategies answered `"Yes, you can pay cash for a 4,500 rupee party order"` despite `ZPOL-PY-02` stating cash on delivery is unavailable above `INR 3,000` (`top1` contradicted itself in the next sentence).
  - `Q11` (`peanut allergy`, `top1`): Flipped `"cross-contact cannot be guaranteed"` into `"The restaurant will ensure cross-contact between dishes and ingredients"`.
  - `Q12` (`two coupon codes`): `top1` answered `"Yes, you can apply both coupon codes"` (`top3` and `rrf_top3` said `"Yes..."` followed by `"stacking codes is not allowed"`).
  - `Q16` (`Gold member 250 INR 3 km`, `rrf_top3`): Inverted to `"Gold members do not receive a free delivery fee"`. (`top1` answered correctly.)
- **Complete pretraining hallucination ignoring retrieved context:**
  - `Q09` (`change mobile number`): All 3 strategies ignored `ZPOL-AC-02` (OTP to both old and new numbers) and invented a 7-step UI walkthrough (`My Profile -> Edit -> Save Changes`), triggering unsupported tokens `1..7`.
- **Cross-document conflation in 3-doc strategies (B & C):**
  - `Q03` (`cancelled after cooking`, `cross_encoder_top3`): Context had `ZPOL-RF-02` (`#1`) and `ZPOL-RF-03` (`#2`). Qwen merged both falsely (`after the restaurant has started preparing it, the entire amount will be refunded`). (`rrf_top3` had `ZPOL-RF-03` `#1` and answered `50%` accurately.)
  - `Q04` (`40 minutes late`, `rrf_top3`): With `ZPOL-DL-01` at `#3`, Qwen applied `ZPOL-RF-03` instead and promised a `"refund of at most 50% of the food value"` for a late delivery. (`top1` and `top3` had `ZPOL-DL-01` `#1` and gave the `INR 75` delay credit.)
  - `Q14` (`ZF-330 dispute form`, `cross_encoder_top3`): Cited `[ZPOL-RF-03]` (wrong document ID) even though `ZPOL-RP-07` was `#1`.
  - `Q16` (`Gold fee`, `cross_encoder_top3`): Combined `INR 3,000` from `ZPOL-PY-02` into `ZPOL-PR-02` and wrongly concluded Gold members are ineligible.
- **Unrecovered retrieval misses:** On `Q01` (`paneer roll compensation`), `ZPOL-RF-01` ranked `#3` in `rrf_top3` (and was absent from `cross_encoder_top1`/`top3`), yet `rrf_top3` still failed to use `ZPOL-RF-01` and asked the user for an order number. `Q05` (`rider not picking up calls`) missed `ZPOL-DL-02` in all 3 strategies and refused/abstained in all 3.

---

## 4. Citation Compliance Analysis

- No fabricated `ZPOL-...` IDs were emitted (`0/72`), **but compliance with citation instructions was very poor (`10%` overall):** only `1` golden row per strategy (`Q13` in A; `Q11` in B and C) and `2` OOS rows (`OOS02` in B; `OOS07` in C) contained valid `[ZPOL-...]` inline citations.
- Non-refused golden answers omitted inline `[ZPOL-...]` tags on **`14/15`** (A), **`12/13`** (B), and **`14/15`** (C) responses. In `Q14` (B), the single citation emitted (`[ZPOL-RF-03]`) pointed to the wrong document; in `Q14` (A/C) and `Q15` (C), Qwen placed non-document tokens in brackets (`[ZF-330]`, `[Tuesday]`).
- **Implication:** In any future `/support/ask` integration, inline citations from `Qwen2.5-0.5B-Instruct` cannot be relied upon alone to construct `sources`; structured source attribution and post-generation checks are essential.

---

## 5. Refusal Behaviour and Dense Similarity Threshold (`0.25`)

All 24 questions were passed to `Qwen/Qwen2.5-0.5B-Instruct` without pre-blocking by the `0.25` threshold to isolate model-level refusal ability:

- **Existing `0.25` similarity threshold:** Blocked `0/16` golden questions (`sim` range `0.3084`–`0.6832`), blocked `5/8` OOS questions (`OOS04` near-OOS `0.1691`, plus all 4 far-OOS `OOS05–OOS08` `0.1016–0.1710`), and passed `3/4` near-OOS questions (`OOS01` `0.3749`, `OOS02` `0.3288`, `OOS03` `0.4331`).
- **Unguarded LLM refusal on OOS:** Without the `0.25` threshold gate, `Qwen2.5-0.5B-Instruct` **failed to abstain on far-OOS queries**, answering from parametric knowledge instead:
  - `OOS05` (`2018 FIFA World Cup`): Hallucinated `"Brazil"` in A & C (also factually wrong), emitted canonical refusal only in B.
  - `OOS06` (`CNN`): Generated textbook neural-network explanations in all 3.
  - `OOS07` (`capital of Japan`): Answered `"Tokyo"` in all 3, and in A & C even cited delivery/delay policies alongside `"Tokyo"`.
  - `OOS08` (`merge sort`): Generated Python code in all 3.
- **Near-OOS (`OOS01–OOS03`, where `sim >= 0.25`):**
  - `OOS01` (`birthday discount`): Qwen refused non-canonically in all 3 (`"I'm sorry, but I can't assist with that"` in A/B; explained missing birthday policy in C) — outperforming the extractive stub, which previously echoed `ZPOL-PY-02`.
  - `OOS02` (`groceries and medicines`) & `OOS03` (`change delivery address`): **Hallucinated `"Yes"` in all 3 strategies**, fabricating unsupported claims from unrelated policies (`ZPOL-QL-01`, `ZPOL-SF-01`, `ZPOL-SF-02`, `ZPOL-PY-02`).

**Conclusion on thresholding:** A pre-generation similarity threshold gate (`>= 0.25` or tuned higher once grounded) remains **strictly necessary** with `Qwen/Qwen2.5-0.5B-Instruct`; prompt instructions alone do not prevent parametric or near-OOS hallucinations.

---

## 6. Recommended Strategy & Phase 4.3 Implications

- **Best pilot strategy: Strategy A (`cross_encoder_top1`)**, because it achieved the highest audited golden semantic accuracy (**6/16** vs. 4/16 RRF Top-3 and 3/16 Cross-Encoder Top-3), fastest mean/median CPU latency (`10.40s` / `8.81s`), zero cross-document policy blending, and aligns with Task 3's top MRR retrieval pipeline (`0.8631`).
- **Why multi-doc Top-3 (`cross_encoder_top3` and `rrf_top3`) underperformed with 0.5B:** Additional context documents increased input length (`336` vs `266` tokens), slowed CPU inference (`12.89s` vs `10.40s`), failed to recover `Q01` (`rrf_top3`), and introduced frequent cross-document contradictions (`Q03`, `Q04`, `Q11`, `Q14`, `Q16`).
- **Honest verdict before Phase 4.3:** This pilot demonstrates that `Qwen/Qwen2.5-0.5B-Instruct` **cannot be deployed as an unconstrained free-form generator** for `/support/ask` (`6/16` unassisted golden accuracy, policy inversions on CoD/allergy/coupons, false refusals on `Q06`/`Q08`, hallucinated UI steps on `Q09`, near-OOS `OOS02–03` hallucinations, `90%` missing inline citations, `~10.4s` CPU latency). Before replacing the deterministic stub in Phase 4.3, we should design strict post-generation verification, better prompt grounding/single-policy verification (or explicit refusal + verified citation attachment), and evaluate carefully whether a tighter similarity threshold, prompt refinement (e.g., 1–2 concise grounded examples), or claim verification is required.
- **Small-sample caveat:** Findings come from `24` synthetic questions (`16` golden + `8` OOS); do not over-generalise or tune final thresholds on this sample alone.
