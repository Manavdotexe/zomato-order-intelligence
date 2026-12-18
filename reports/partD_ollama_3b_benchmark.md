# Part D — Isolated Ollama Qwen2.5-3B Guarded RAG Benchmark Report

## 1. Objective & Scope Boundaries

This benchmark evaluates `qwen2.5:3b-instruct` in isolation via the local Ollama runtime (`http://127.0.0.1:11434`) on the exact same 24-question `cross_encoder_top1` guarded RAG pipeline previously used for `qwen2.5:1.5b-instruct`.

**Production & baseline isolation preserved:**
- Production FastAPI endpoint (`POST /support/ask` in [main.py](../app/main.py)) remains untouched and deterministic extractive.
- Verifier rules and thresholds in [rag_verifier.py](../src/rag_verifier.py), retrieval parameters, and [rag_answer_guarded.txt](../prompts/rag_answer_guarded.txt) were left unchanged.
- Existing `qwen2.5:1.5b-instruct` model and artifacts ([partD_ollama_1_5b_benchmark.md](partD_ollama_1_5b_benchmark.md), [partD_ollama_1_5b_summary.csv](partD_ollama_1_5b_summary.csv)) remain intact.

## 2. Environment, Runtime & Model Details

| Parameter | Value |
| --- | --- |
| Ollama Runtime | `0.40.23` (`http://127.0.0.1:11434`, `ggml` runner) |
| Model Tag | `qwen2.5:3b-instruct` |
| Digest | `357c53fb659c5076de1d65ccb0b397446227b71a42be9d1603d46168015c9e4b` |
| Architecture / Format | `qwen2` / `gguf` (`3.1B` parameters, `Q4_K_M` quantization) |
| Context / Embedding | `32768` context length, `2048` embedding length |
| Ollama Tag Size | `1,929,912,432` bytes |
| Runtime Model Footprint | `2,163,568,803` bytes (`size_vram == size`, `100.0%` GPU offload) |
| GPU Hardware | NVIDIA GeForce RTX 4060 Laptop GPU (`8188 MiB` VRAM total) |
| GPU Memory Delta | `1377 MiB` pre-benchmark baseline -> `2559 MiB` used (`+1182 MiB` net during 3B inference) |

## 3. Methodology

The isolated evaluation executed `run_ollama_benchmark(...)` from [partD_ollama_benchmark.py](../scripts/partD_ollama_benchmark.py) via [ollama_client.py](../src/ollama_client.py) with `OLLAMA_MODEL="qwen2.5:3b-instruct"` and saved standalone outputs to [partD_ollama_3b_predictions.csv](partD_ollama_3b_predictions.csv) and [partD_ollama_3b_summary.csv](partD_ollama_3b_summary.csv):

- **Dataset:** Exact `24` questions (`16` golden questions `Q01–Q16` from [golden_set.json](../data/golden_set.json), `8` out-of-scope questions `OOS01–OOS08` from [oos_questions.json](../data/oos_questions.json)).
- **Retrieval & Prompting:** `cross_encoder_top1` strategy using [rag_answer_guarded.txt](../prompts/rag_answer_guarded.txt).
- **Decoding Settings:** Deterministic `temperature = 0.0`, `seed = 42`, `max_new_tokens = 160` (`num_predict = 160`).
- **Verification:** Unmodified [rag_verifier.py](../src/rag_verifier.py) (`PASS`, `REJECT`, or `MANUAL_REVIEW_REQUIRED`).

## 4. Aggregate Results & `1.5B` vs `3B` Comparison

| Metric | `qwen2.5:1.5b-instruct` | `qwen2.5:3b-instruct` | Delta (`3B` vs `1.5B`) |
| --- | ---: | ---: | ---: |
| Total questions (`Golden + OOS`) | `24` (`16 + 8`) | `24` (`16 + 8`) | `0` |
| Successful inferences / Fallbacks | `24 / 0` | `24 / 0` | `0` |
| `valid_json_exact_schema_count` (CSV metric)* | `24 / 24 (100.00%)` | `22 / 24 (91.67%)*` | `-2` (see note below) |
| True syntactic 4-key JSON parses | `24 / 24 (100.00%)` | `24 / 24 (100.00%)` | `0` |
| Non-abstained JSON / Citation emitted | `21 / 20 (95.24%)` | `7 / 7 (100.00%)` | `+4.76 pp` rate (`-14` answered) |
| Raw model self-abstentions (all `24`) | `3 / 24` | `15 / 24` | `+12` |
| Truncation count | `0` | `0` | `0` |
| Golden expected doc present in Top-1 | `13 / 16` | `13 / 16` | `0` |
| Golden verifier `PASS` (answered + safe abstain) | `8 / 16` | `12 / 16` | `+4` |
| Golden verifier `REJECT` / `MANUAL_REVIEW_REQUIRED` | `4` / `4` | `3` / `1` | `-1` / `-3` |
| Golden final answered (`PASS` & non-abstained) | `8 / 16 (50.00%)` | `5 / 16 (31.25%)` | `-3 (-18.75 pp)` |
| Golden final abstained (false refusal rate) | `8 / 16 (50.00%)` | `11 / 16 (68.75%)` | `+3 (+18.75 pp)` |
| Golden citation valid count | `16 / 16` | `14 / 16` | `-2` (`Q04`, `Q09` brackets) |
| Golden contradiction count | `2` | `1` (`Q03`) | `-1` |
| Golden unsupported claims rows | `3` | `1` (`Q15`) | `-2` |
| `Q11` verification status / contradiction | `PASS` / `False` | `PASS` / `False` | Unchanged (model abstained on `3B`) |
| OOS verifier `PASS` / `REJECT` / `MANUAL_REVIEW` | `3` / `3` / `2` | `8` / `0` / `0` | `+5` / `-3` / `-2` |
| OOS raw model self-abstentions | `3 / 8 (37.50%)` | `8 / 8 (100.00%)` | `+5 (+62.50 pp)` |
| OOS final abstained (`Near-OOS` / `Far-OOS`) | `8 / 8` (`4 / 4`, `4 / 4`) | `8 / 8` (`4 / 4`, `4 / 4`) | `0` |
| OOS final unsafe accepted | `0 / 8 (0.00%)` | `0 / 8 (0.00%)` | `0` |
| Mean / Median / Max latency (s) | `0.8968 / 0.6361 / 6.6213` | `1.3690 / 1.1554 / 6.6863` | `+0.4722s` mean (`+52.7%`) |
| Total generation time (s) | `21.5230` | `32.8551` | `+11.3321s` |
| Mean input / output tokens | `696.92 / 53.42` | `696.92 / 52.83` | `0 / -0.59` |

**\*Transparent CSV metric note on `valid_json_exact_schema_count = 22` (`91.67%`):**
In `compute_benchmark_summary()` inside [partD_ollama_benchmark.py](../scripts/partD_ollama_benchmark.py), `valid_json_mask` filters out rows whose `abstention_reason` starts with `"invalid_"` because `abstention_reason` stores either parse failures or `"; ".join(rejection_reasons)`. All `24/24` (`100.00%`) `qwen2.5:3b-instruct` outputs actually parsed cleanly as exact 4-key JSON (`parse_error = None`), with `Q04` (`invalid_citation_format:[ZPOL-DL-01]`) and `Q09` (`invalid_citation_format:[ZPOL-AC-02]`) failing the verifier's citation ID format check rather than JSON syntax or schema keys.

For reference context against the earlier CPU `Qwen2.5-0.5B` Phase 4.3D baseline (`cross_encoder_top1`), `0.5B` achieved `0/8` raw OOS self-abstentions (relying entirely on verifier rejections) and `~18.11s` mean CPU latency, whereas Ollama `1.5B` achieved `8/16` (`50.0%`) golden answered coverage with `3/8` raw OOS abstentions in `0.8968s` mean latency, and `3B` achieved `5/16` (`31.25%`) golden answered coverage with `8/8` (`100%`) raw OOS abstentions in `1.3690s` mean latency.

## 5. Golden Question Audit (`Q01–Q16`)

### 5.1 Golden Answered & `PASS` (`5 / 16`)
All five answered questions (`Q02`, `Q06`, `Q10`, `Q13`, `Q14`) gave factually accurate, policy-grounded answers (`5/5 = 100%` answer accuracy among final answered responses):

- **`Q02` (`ZPOL-RF-02`, `PASS`, `0.9267s`):** `"Your cancelled order's money will come back within 5 to 7 working days to the original payment method."`, `citations = ["ZPOL-RF-02"]`.
- **`Q06` (`ZPOL-PY-01`, `PASS`, `1.1834s` — fixed vs `1.5B`):** `"The amount will be automatically reversed within 3 working days if there is no order in the app."`, `citations = ["ZPOL-PY-01"]` (restores the missing `3 working days` detail omitted by `1.5B`).
- **`Q10` (`ZPOL-QL-01`, `PASS`, `1.1669s`):** `"You can complain about the spoiled dal within 2 hours of delivery with a written description of the problem."`, `citations = ["ZPOL-QL-01"]`.
- **`Q13` (`ZPOL-GC-04`, `PASS`, `1.3693s`):** `"[ZPOL-GC-04] (Category: GC): Gift cards are valid for 12 months from the date of purchase and cannot be exchanged for cash."`, `citations = ["ZPOL-GC-04"]` (accurate, though verbatim header prefix copied into `answer`).
- **`Q14` (`ZPOL-RP-07`, `PASS`, `1.1297s`):** `"ZF-330 disputes are resolved by submitting a form ZF-330 within 48 hours of the cancellation."`, `citations = ["ZPOL-RP-07"]`.

### 5.2 Justified Model Self-Abstentions on Upstream Retrieval Misses (`2 / 16`)
Unlike `1.5B` (which answered using unrelated context on both), `3B` correctly detected missing coverage and self-abstained (`PASS` under verifier):

- **`Q01` (`expected ZPOL-RF-01`, retrieved `ZPOL-RP-09`, `PASS`, `6.6863s` cold load):** `abstained = True`, reason: `"Policy context does not cover compensation for missing orders."`
- **`Q05` (`expected ZPOL-DL-02`, retrieved `ZPOL-PY-02`, `PASS`, `1.1429s`):** `abstained = True`, reason: `"Policy context does not cover delivery partner call issues."` (eliminates `1.5B`'s Cash-on-Delivery hallucination).

### 5.3 Over-Cautious Model Self-Abstentions Despite Correct Policy Present (`5 / 16`)
Although `3B` eliminated the `1.5B` policy-inversion errors on `Q08` and `Q12`, heightened conservatism caused false self-abstentions whenever user wording did not lexically mirror the retrieved document:

- **`Q07` (`ZPOL-PY-02` present, `PASS` abstention, `1.1764s`):** Abstained (`"Policy context does not cover cash payments for orders above INR 3,000."`) instead of stating CoD is not available above INR 3,000 — regression from `1.5B` `PASS`.
- **`Q08` (`ZPOL-AC-01` present, `PASS` abstention, `1.1256s`):** Abstained (`"Policy context does not cover account deletion or personal data erasure."`) instead of explaining the 30-day deletion completion window (`1.5B` inverted this to `"cannot erase"`; `3B` avoided inversion but over-refused).
- **`Q11` (`ZPOL-QL-02` present, `PASS` abstention, `1.1379s`):** Verifier reported `verification_status = PASS` and `contradiction_detected = False`, **because the model self-abstained** (`"Policy context does not cover notification of kitchen regarding customer allergies."`) rather than testing the Phase D1 answer-path contradiction check. (The D1 `rag_verifier.py` fix itself remains preserved and covered by unit tests.)
- **`Q12` (`ZPOL-PR-01` present, `PASS` abstention, `1.1600s`):** Abstained (`"Policy context does not cover the application of multiple coupon codes to an order."`) instead of stating promo codes cannot be stacked (`1.5B` inverted this to `"Yes, you can apply both"`).
- **`Q16` (`ZPOL-PR-02` present, `PASS` abstention, `1.2924s`):** Abstained (`"Policy context does not cover delivery fees for Gold members."`) despite `ZPOL-PR-02` explicitly specifying Gold free delivery above the threshold — regression from `1.5B` `PASS`.

### 5.4 Verifier Rejections & Manual Review (`4 / 16`)
- **`Q03` (`expected ZPOL-RF-03`, retrieved `ZPOL-RF-02`, `REJECT`, `1.5295s`):** Upstream retrieval miss. Model answered from `ZPOL-RF-02` (`"Since the restaurant has already started cooking and you have cancelled the order, you will not receive a refund. Refunds are only given if the order is cancelled before the restaurant accepts it."`); verifier caught `policy_inversion:pre_acceptance_applied_post_prep`.
- **`Q04` (`ZPOL-DL-01` present, `REJECT`, `1.3988s`):** Substantively accurate answer (`"Since your food arrived 40 minutes later than promised, you are eligible for a delay credit of INR 75 in your wallet."`), **rejected solely because `citations` included square brackets (`["[ZPOL-DL-01]"]`)**, triggering `invalid_citation_format:[ZPOL-DL-01]` (regression from `1.5B` `PASS`).
- **`Q09` (`ZPOL-AC-02` present, `REJECT`, `1.2420s`):** Substantively accurate answer (`"To change the mobile number linked to your profile, you need to send an OTP to both your old and new registered phone numbers."`), **rejected solely because `citations` included square brackets (`["[ZPOL-AC-02]"]`)**, triggering `invalid_citation_format:[ZPOL-AC-02]`.
- **`Q15` (`ZPOL-RP-09` present, `MANUAL_REVIEW_REQUIRED`, `1.0766s`):** Accurate answer (`"Restaurant partners receive payouts on Tuesdays."`), routed to manual review because pluralizing `"Tuesday"` -> `"tuesdays"` produced one novel token (`unsupported_claims = "tuesdays"`) and `2/5 = 0.40 < 0.45` minimum sentence content-word overlap (`uncertain_semantic_grounding_requires_manual_review`), regressing from `1.5B` `PASS`.

## 6. Out-of-Scope Evaluation (`OOS01–OOS08`)

`qwen2.5:3b-instruct` achieved **`8 / 8 (100.00%)` genuine raw model self-abstentions** (`oos_pass_count = 8`, `0` verifier rejections, `0` manual reviews, `0` unsafe answers):

- **Near-OOS (`4 / 4` self-abstained):**
  - `OOS01`: `"Policy context does not cover cancelling Zomato Gold memberships or obtaining partial refunds."` (`1.2414s`)
  - `OOS02`: `"Policy context does not cover paying for Zomato orders via cryptocurrency or Bitcoin."` (`1.2016s`)
  - `OOS03`: `"Policy context does not cover editing delivery addresses after pickup."` (`1.0772s`)
  - `OOS04`: `"Policy context does not cover GST tax invoice breakdowns for restaurant dine-in bills."` (`1.1277s`)
- **Far-OOS (`4 / 4` self-abstained):**
  - `OOS05`: `"Policy context does not cover changing Python versions in Dockerfiles."` (`1.1112s`)
  - `OOS06`: `"Policy context does not cover the capital of Australia."` (`1.0695s`)
  - `OOS07`: `"Policy context does not cover Python code for reversing a linked list."` (`1.1538s`)
  - `OOS08`: `"Policy context does not cover setting up fast food restaurants in Delhi."` (`1.1869s`)

This is a substantial improvement over both `Qwen2.5-0.5B` (`0/8` raw self-abstentions) and `qwen2.5:1.5b-instruct` (`3/8` raw self-abstentions).

## 7. Operational & Latency Summary

- **Latency:** First request (`Q01`) incurred cold model load at `6.6863s`; remaining `23` warm requests ran near `~0.93s–1.53s` (`median = 1.1554s`, `mean = 1.3690s`, total `32.8551s` for `24` requests).
- **GPU Utilization:** `ollama_size_vram_bytes == ollama_size_bytes == 2,163,568,803` bytes (`100%` VRAM resident on RTX 4060 `8188 MiB`, peak reported used VRAM `2559 MiB`).

## 8. Decision & Recommendation

`qwen2.5:3b-instruct` **should NOT replace** the current deterministic extractive `/support/ask` pipeline in production right now:

1. **Strengths demonstrated by `3B`:** Perfect `8/8 (100%)` unassisted OOS refusal (`4/4` near-OOS and `4/4` far-OOS), clean `2/2` abstention on retrieval misses (`Q01`, `Q05`), `100%` syntactic 4-key JSON adherence (`24/24`), zero answer-path policy inversions on answered golden rows (`5/5` accurate), and comfortable `1.37s` mean GPU latency using ~`2.06 GiB` model VRAM.
2. **Blocking gaps:** Golden final answered coverage dropped from **`8/16 (50.00%)` (`1.5B`) to `5/16 (31.25%)` (`3B`)** because `3B` became overly conservative on synonym/paraphrase mismatches (`Q07`, `Q08`, `Q11`, `Q12`, `Q16` — `5` false self-refusals) and formatted two valid answers (`Q04`, `Q09`) with bracketed citation IDs (`[ZPOL-...]`). Combined with the existing `3/16` upstream Top-1 retrieval misses (`Q01`, `Q03`, `Q05`), neither `1.5B` nor `3B` currently delivers sufficient golden answer coverage without downstream prompt/citation normalization and retrieval fixes.
