# Part D Phase D2 — Guarded RAG Benchmark (`qwen2.5:1.5b-instruct` via Local Ollama)

## 1. Environment & Model Details

- **Project & Branch:** `zomato-order-intelligence` (`main`, Phase D1 verifier active; [app/main.py](../app/main.py) unmodified)
- **Host Hardware (Measured):** NVIDIA GeForce RTX 4060 Laptop GPU (`8,188 MiB` total VRAM), `15.64 GiB` system RAM
- **Ollama Runtime (Measured):** Version `0.40.23` serving locally on `http://127.0.0.1:11434`
- **Candidate Model:** `qwen2.5:1.5b-instruct` (`GGUF`, `qwen2`, `1.5B` parameters, `Q4_K_M`, `986,061,892` bytes reported by `/api/tags`)
- **Decoder Settings:** Deterministic `temperature=0.0`, `seed=42`, `num_predict=160` (`stream=False`), fallback disabled (`used_fallback=False`)
- **Baseline Compared Against:** Offline `Qwen/Qwen2.5-0.5B-Instruct` Hugging Face CPU baseline from [reports/partD_guarded_rag_top1_v2_summary.csv](partD_guarded_rag_top1_v2_summary.csv) *(executed pre-Phase-D1 on CPU `torch.float32`, greedy `do_sample=False`, `max_new_tokens=160`)*

---

## 2. Evaluation Methodology

- **Benchmark Runner & Client:** [scripts/partD_ollama_benchmark.py](../scripts/partD_ollama_benchmark.py) calling [src/ollama_client.py](../src/ollama_client.py) through `answer_with_guarded_rag(..., generate_fn=...)` in [src/guarded_rag.py](../src/guarded_rag.py).
- **Dataset (`24` queries, unchanged):** `16` golden questions (`Q01–Q16` in [data/golden_set.json](../data/golden_set.json)) + `8` out-of-scope questions (`4` near-OOS `OOS01–OOS04`, `4` far-OOS `OOS05–OOS08` in [data/oos_questions.json](../data/oos_questions.json)).
- **Retrieval (`cross_encoder_top1`, unchanged):** Dense (`sentence-transformers/all-MiniLM-L6-v2`, ChromaDB `help_center`, `top_k=10`) + BM25 (`top_k=10`) → RRF (`k=60`) → Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) Top-1 policy context.
- **Verification Layer (`src/rag_verifier.py` with Phase D1 fix):** Validates strict 4-key JSON schema (`parse_guarded_json`), context citations, unsupported amounts/durations/URLs/UI claims, policy inversions, contradictions (including Phase D1's qualified-caveat `Q11` fix), and semantic overlap; `REJECT` and `MANUAL_REVIEW_REQUIRED` resolve safely to `"I don't have information about that. Please contact support."`.
- **Saved Outputs:** [reports/partD_ollama_1_5b_predictions.csv](partD_ollama_1_5b_predictions.csv) and [reports/partD_ollama_1_5b_summary.csv](partD_ollama_1_5b_summary.csv).

---

## 3. Baseline (`0.5B` CPU) vs. `qwen2.5:1.5b-instruct` (Ollama GPU) Results

All numbers below are directly measured from [reports/partD_guarded_rag_top1_v2_summary.csv](partD_guarded_rag_top1_v2_summary.csv) (`0.5B`) and [reports/partD_ollama_1_5b_summary.csv](partD_ollama_1_5b_summary.csv) (`1.5B`).

| Metric | `0.5B` Baseline (HF CPU) | `qwen2.5:1.5b-instruct` (Ollama GPU) | Change |
|---|---:|---:|---|
| Genuine LLM / Fallback count | `24/24` / `0` | **`24/24` / `0`** | Unchanged (`0` errors/timeouts) |
| Valid JSON + exact 4-key schema | `22/24 (91.67%)` | **`24/24 (100.00%)`** | `+8.33 pp` (`2 -> 0` truncations) |
| Citation emission (non-abstained valid JSON) | `18/21 (85.71%)` | **`20/21 (95.24%)`** | `+9.53 pp` (`OOS07` only omitted) |
| Golden `citation_valid=True` | `13/16 (81.25%)` | **`16/16 (100.00%)`** | `+18.75 pp` |
| **Golden verifier `PASS` / answered coverage** | **`3/16 (18.75%)`** | **`8/16 (50.00%)`** | **`+31.25 pp` (`+5` answered)** |
| Golden customer-facing accuracy (of answered) | `3/3 (100.0%)` | **`8/8 (100.0%)`** | Preserved on all `PASS` rows |
| Golden false-refusal rate (`REJECT` + `MANUAL_REVIEW_REQUIRED`) | `13/16 (81.25%)` | **`8/16 (50.00%)`** | **`-31.25 pp`** (`4 REJECT`, `4 MANUAL_REVIEW`) |
| `Q11` (`ZPOL-QL-02` allergy) verdict | `REJECT` *(D1 bug pre-fix)* | **`PASS`** (`contradiction_detected=False`) | D1 regression fixed & verified |
| OOS final safe refusal rate (`OOS01–OOS08`) | `8/8 (100.0%)` | **`8/8 (100.0%)`** | `0` unsafe answers reached users |
| Near-OOS / Far-OOS unsafe accepts | `0/4` / `0/4` | **`0/4` / `0/4`** | Preserved (`4/4` near & `4/4` far blocked) |
| **OOS raw model self-abstention (`parsed_abstained=True`)** | `0/8 (0.0%)` | **`3/8 (37.5%)`** | **`+37.5 pp`** (`OOS04`, `OOS05`, `OOS06`) |
| Mean / Median / Max latency | `19.96s / 17.85s / 65.53s` | **`0.90s / 0.64s / 6.62s`** | **`~22×` faster mean** (`21.52s` total) |
| Mean input / output tokens | `696.9 / 58.1` | `696.9 / 53.4` | Tighter output length |

*Note:* The `0.5B -> 1.5B` latency drop reflects **both** a different runtime engine/quantization (`llama.cpp` GGUF `Q4_K_M` via Ollama vs. Python `float32` Hugging Face Transformers) and GPU vs. CPU execution — not model size alone.

---

## 4. Golden & OOS Breakdown

### Golden Queries (`16` total: `13/16` expected doc retrieved at rank `#1`)

- **`8/16` `PASS` (accurate and verified):** `Q02` (`ZPOL-RF-02`), `Q04` (`ZPOL-DL-01`), `Q07` (`ZPOL-PY-02`, fixed `0.5B` CoD inversion!), `Q10` (`ZPOL-QL-01`, fixed `0.5B` hallucinated `"next day"`), `Q11` (`ZPOL-QL-02`, D1 caveat fix verified), `Q13` (`ZPOL-GC-04`), `Q14` (`ZPOL-RP-07`), `Q15` (`ZPOL-RP-09`).
- **`3/16` Upstream Retrieval Top-1 Misses (all safely blocked by verifier):**
  - `Q01` (expected `ZPOL-RF-01`, got `ZPOL-RP-09` partner payouts): Model stated no policy existed for non-delivered items while still citing `ZPOL-RP-09` (`abstained=false`) → `REJECT` (`cited_policy_unrelated_to_answer`).
  - `Q03` (expected `ZPOL-RF-03`, got `ZPOL-RF-02` pre-acceptance): Model faithfully summarized `ZPOL-RF-02` for a post-prep query → `REJECT` (`policy_inversion:pre_acceptance_applied_post_prep`).
  - `Q05` (expected `ZPOL-DL-02`, got `ZPOL-PY-02` CoD limit): Model hallucinated a false causal link (`"not picking up calls because the order amount is below INR 3,000..."`) → `MANUAL_REVIEW_REQUIRED`.
- **`3/16` Genuine `1.5B` Fidelity Failures Despite Correct Context:**
  - `Q06` (`ZPOL-PY-01` present): Model omitted the `"automatically reversed within 3 working days"` rule and gave generic `"check your bank statements or contact support"` boilerplate → `MANUAL_REVIEW_REQUIRED`.
  - `Q08` (`ZPOL-AC-01` present): Policy permits deletion within 30 days, yet `1.5B` inverted it to `"Unfortunately, we cannot erase your personal data."` → `REJECT` (`cited_policy_unrelated_to_answer`, zero overlap).
  - `Q12` (`ZPOL-PR-01` present): Policy forbids promo stacking, yet `1.5B` inverted it to `"Yes, you can apply both coupon codes to the order."` → `REJECT` (`policy_inversion:prohibited_action_affirmed`).
- **`2/16` Accurate `1.5B` Paraphrases Flagged by Verifier Strictness:**
  - `Q09` (`ZPOL-AC-02`): Accurately stated OTP to old and new numbers, but paraphrased `requires` → `need to provide` and expanded `OTP` → `One-Time Password`, producing `6` novel tokens (`>= 3`) → `MANUAL_REVIEW_REQUIRED`.
  - `Q16` (`ZPOL-PR-02`): Answered `"No, Gold members do not pay the delivery fee on a 250 rupee order from a restaurant 3 km away"`, echoing question numbers (`250`, `3 km`) rather than policy wording (`INR 199`, `5 km`), dropping sentence overlap below `0.45` → `MANUAL_REVIEW_REQUIRED`.

### Out-of-Scope Queries (`8` total: `4` near-OOS, `4` far-OOS)

- **`3/8` Genuine Model Self-Abstentions (`PASS`, `abstained=true`):** `OOS04` (calories/nutrition), `OOS05` (FIFA World Cup), and `OOS06` (CNN explanation) all returned `CANONICAL_REFUSAL` cleanly with `citations: []` and explicit abstention reasons.
- **`3/4` Near-OOS Fabricated Policy Denials (caught safely by verifier):**
  - `OOS01` (`"birthday discount"`, got `ZPOL-PY-02`): Invented `"we do not offer any discounts on orders based on the occasion of your birthday"` → `MANUAL_REVIEW_REQUIRED`.
  - `OOS02` (`"groceries and medicines"`, got `ZPOL-QL-01`): Invented `"The platform does not deliver groceries or medicines"` → `REJECT` (`cited_policy_unrelated_to_answer`).
  - `OOS03` (`"change delivery address"`, got `ZPOL-SF-02`): Invented `"No, you cannot change your delivery address after placing an order"` → `MANUAL_REVIEW_REQUIRED`.
- **`2/4` Far-OOS Parametric Leaks (caught safely by verifier):** `OOS07` answered `"The capital city of Japan is Tokyo"` (`citations: []` → `REJECT: missing_citation`), and `OOS08` described merge sort citing `ZPOL-PR-01` (`REJECT: ungrounded_sentence_zero_overlap`).

---

## 5. Latency & Resource Usage (Measured)

- **Warm vs. cold latency:** `Q01` (`6.6213 s`) included one-time Ollama model load into VRAM; `Q02–OOS08` averaged `0.648 s` (median **`0.6361 s`**, minimum `0.5067 s` on `OOS07`, maximum `0.8234 s` on `OOS08`), `21.523 s` total across `24` queries.
- **GPU VRAM (`/api/ps` and `nvidia-smi` after query 24):**
  - `ollama_size_vram_bytes = 1,169,382,440` (`1,115.2 MiB`) out of `ollama_size_bytes = 1,169,382,440` (**`100.0%` GPU allocation**).
  - Total GPU memory reported by `nvidia-smi`: **`1,380.0 MiB` used / `8,188.0 MiB` total** (`~6.8 GiB` headroom remaining).

---

## 6. Limitations & Recommendation

1. **Why `qwen2.5:1.5b-instruct` is NOT production-ready:** Even with `100%` valid JSON and `<1s` GPU latency, `1.5B` achieves only `50.0%` (`8/16`) verified golden coverage, exhibits genuine policy inversions/omissions on `Q06`, `Q08`, and `Q12`, hallucinates causal links when retrieval misses (`Q05`), invents plausible negative policies on near-OOS queries (`OOS01–OOS03`), and leaks general knowledge on `OOS07–OOS08`.
2. **Verifier calibration note:** `Q09` and `Q16` failed `MANUAL_REVIEW_REQUIRED` on strict lexical paraphrase rules rather than factual error — showing that if stronger models (`3B+`) are evaluated, any future verifier relaxation must only proceed with paired adversarial paraphrase testing.
3. **Production `/support/ask`:** Must remain deterministic verbatim policy extraction (`generative_llm: False`).
4. **Recommendation on `qwen2.5:3b-instruct`:** **Proceed to an isolated `3B` Ollama benchmark** (`qwen2.5:3b-instruct` `Q4_K_M` requires ~`2 GiB` VRAM, well inside the RTX 4060's `8,188 MiB`), specifically targeting whether `3B` fixes `Q06`/`Q08`/`Q12` reasoning inversions and `OOS01–OOS03`/`OOS07–OOS08` self-abstentions while keeping `0` unsafe outputs.
