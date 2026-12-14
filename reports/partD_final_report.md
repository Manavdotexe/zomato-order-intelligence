# Part D - Retrieval-Augmented Customer Support and Guardrails

## 1. Overview

Part D implements and evaluates a customer-support intelligence pipeline using the synthetic food-delivery dataset generated for this project.

The work covers:
1. Prompt-engineered ticket triage.
2. Policy-document retrieval index.
3. Dense, sparse, hybrid and reranked retrieval.
4. Grounded answers with a similarity-threshold guardrail.
5. Input, content and output safety guardrails.
6. Answer-quality evaluation and human comparison.

The policy corpus contains 18 synthetic help-centre documents. Retrieval performance is evaluated against 16 golden questions, and out-of-scope behaviour is evaluated against eight additional questions.

**Implementation note:** Ticket classification (Task 1) runs genuine local generative LLM inference (`Qwen/Qwen2.5-0.5B-Instruct` via `src/llm.py` and `app/triage.py`, zero fallback usage). Grounded answer generation in production `/support/ask` (Task 4) intentionally remains deterministic policy-grounded extraction over Hybrid RRF + Cross-Encoder retrieval (with Level-2 input heuristics in Task 5.1) because preserved offline generative/guarded RAG prototypes (`scripts/partD_rag_pilot.py`, `scripts/partD_guarded_rag.py`) showed `18.75%` golden pass rate and policy inversions with the `0.5B` model and are **not production-ready**. For Task 6, the deterministic baseline (`scripts/partD_judge_eval.py`) is complemented by an experimental genuine `Qwen/Qwen2.5-0.5B-Instruct` judge (`scripts/partD_llm_judge_eval.py`). See the consolidated capstone report [reports/partD_support_assistant.md](file:///d:/masai/zomato-order-intelligence/reports/partD_support_assistant.md) for the complete architecture, experimental RAG studies, and LLM-as-a-judge comparison.

---

## 2. Task 1 - Prompt-engineered ticket triage

### Objective and model configuration

Classify support tickets into exactly one of six categories (`refund`, `wrong_item`, `payment_failure`, `account`, `delivery_delay`, `food_quality`) using genuine local LLM inference and strict JSON output validation.

- **Model and runtime:** `Qwen/Qwen2.5-0.5B-Instruct` loaded once as a CPU singleton (`torch.float32`, `model.eval()`, `torch.no_grad()`) via `src/llm.py`.
- **Decoding settings:** Deterministic greedy decoding (`GenerationConfig(do_sample=False, temperature=None, top_p=None, top_k=None, max_new_tokens=48)`) with the tokenizer's chat template.
- **Fallback policy:** Disabled (`allow_fallback=False`, `use_fallback=False`); model load or generation errors raise `LLMInferenceError` instead of falling back to regex rules. All 200 evaluation calls recorded `used_fallback=False` and `is_genuine_llm=True`.

### Methodology and disjointness audit

Two prompt templates were evaluated via `scripts/partD_triage.py`:

- `prompts/triage_zero_shot.txt` (zero-shot role, labels, constraints, JSON schema)
- `prompts/triage_few_shot.txt` (same instructions plus six worked examples, one per category)

Prompt insertion uses safe single-placeholder replacement (`prompt.replace("{ticket_text}", text, 1)`) so literal JSON braces in the templates remain intact.

Both prompts were evaluated in a single pass per mode (200 total model inferences: 100 zero-shot + 100 few-shot) on the fixed sample `tickets.sample(n=100, random_state=42)` from `data/tickets.csv` (600 total tickets). Normalised text checks confirmed 0 overlaps between the 6 worked examples and the 100-ticket sample, with 11 to 19 unused distinct ticket texts remaining per category. Responses must parse to `{"category": "<allowed_label>"}` (with optional outer Markdown JSON fence unwrapping); malformed JSON, extra keys, prose-wrapped text, or unknown labels remain `None` (`__INVALID__`) and count as incorrect.

### Overall results (Genuine Qwen2.5-0.5B-Instruct vs. prior regex baseline)

| Method / Prompt Mode | Engine | Sample | Accuracy | Invalid Count (Rate) | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Mean Latency (s/ticket) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Historical baseline (zero- & few-shot) | Deterministic regex (`_fallback_generate`, prompt-agnostic) | 100 | 0.6000 | 0 (0.0000) | 0.87 | 0.66 | 0.63 | — | — |
| **Zero-shot LLM (`triage_zero_shot.txt`)** | `Qwen/Qwen2.5-0.5B-Instruct` (CPU greedy) | 100 | **0.4300** | 0 (0.0000) | 0.4700 | 0.3924 | 0.3342 | 0.3448 | 1.274 |
| **Few-shot LLM (`triage_few_shot.txt`)** | `Qwen/Qwen2.5-0.5B-Instruct` (CPU greedy) | 100 | **0.8200** | 0 (0.0000) | 0.7158 | 0.7984 | 0.7474 | 0.7593 | 1.823 |

Key findings from the comparison:

- **Zero-shot LLM vs. prior regex baseline:** Under zero-shot prompting alone, `Qwen/Qwen2.5-0.5B-Instruct` achieved **43.0% accuracy** — **17.0 percentage points worse** than the historical regex fallback (`60.0%`). Small-model LLM inference without task examples does not automatically outperform domain keywords.
- **Few-shot LLM vs. zero-shot LLM and regex:** Adding six worked examples raised accuracy from **43.0% to 82.0%** (**+39.0 pp** over zero-shot LLM, **+22.0 pp** over the prior regex baseline) and raised Macro F1 from `0.3342` to `0.7474`.
- **Per-ticket comparison (zero-shot vs. few-shot):** Predictions differed on **50 of 100 tickets** (`both_correct=42`, `few_shot_fixed=40`, `zero_shot_only_correct=1` on `ticket_id=427`, `both_wrong=17`), directly demonstrating that the model genuinely conditions on the prompt examples.

### Per-class results

#### Zero-shot LLM (`Qwen/Qwen2.5-0.5B-Instruct`)

| Category | Precision | Recall | F1 | Support | Invalid |
|---|---:|---:|---:|---:|---:|
| refund | 1.0000 | 0.2308 | 0.3750 | 13 | 0 |
| wrong_item | 0.3051 | 1.0000 | 0.4675 | 18 | 0 |
| payment_failure | 0.5152 | 0.7391 | 0.6071 | 23 | 0 |
| account | 1.0000 | 0.3846 | 0.5556 | 13 | 0 |
| delivery_delay | 0.0000 | 0.0000 | 0.0000 | 18 | 0 |
| food_quality | 0.0000 | 0.0000 | 0.0000 | 15 | 0 |

Zero-shot averages: Macro P/R/F1 = `0.4700 / 0.3924 / 0.3342`; Weighted P/R/F1 = `0.4334 / 0.4300 / 0.3448`.

#### Few-shot LLM (`Qwen/Qwen2.5-0.5B-Instruct`)

| Category | Precision | Recall | F1 | Support | Invalid |
|---|---:|---:|---:|---:|---:|
| refund | 1.0000 | 1.0000 | 1.0000 | 13 | 0 |
| wrong_item | 0.7083 | 0.9444 | 0.8095 | 18 | 0 |
| payment_failure | 0.9200 | 1.0000 | 0.9583 | 23 | 0 |
| account | 1.0000 | 0.8462 | 0.9167 | 13 | 0 |
| delivery_delay | 0.6667 | 1.0000 | 0.8000 | 18 | 0 |
| food_quality | 0.0000 | 0.0000 | 0.0000 | 15 | 0 |

Few-shot averages: Macro P/R/F1 = `0.7158 / 0.7984 / 0.7474`; Weighted P/R/F1 = `0.7191 / 0.8200 / 0.7593`.

### Confusion matrices and per-class weaknesses

#### Zero-shot 6×6 confusion matrix (rows = actual, columns = predicted; invalid = 0 in all rows)

| Actual \ Predicted | refund | wrong_item | payment_failure | account | delivery_delay | food_quality | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|
| refund (13) | 3 | 0 | 10 | 0 | 0 | 0 | 0 |
| wrong_item (18) | 0 | 18 | 0 | 0 | 0 | 0 | 0 |
| payment_failure (23) | 0 | 6 | 17 | 0 | 0 | 0 | 0 |
| account (13) | 0 | 2 | 6 | 5 | 0 | 0 | 0 |
| delivery_delay (18) | 0 | 18 | 0 | 0 | 0 | 0 | 0 |
| food_quality (15) | 0 | 15 | 0 | 0 | 0 | 0 | 0 |

#### Few-shot 6×6 confusion matrix (rows = actual, columns = predicted; invalid = 0 in all rows)

| Actual \ Predicted | refund | wrong_item | payment_failure | account | delivery_delay | food_quality | Invalid |
|---|---:|---:|---:|---:|---:|---:|---:|
| refund (13) | 13 | 0 | 0 | 0 | 0 | 0 | 0 |
| wrong_item (18) | 0 | 17 | 0 | 0 | 1 | 0 | 0 |
| payment_failure (23) | 0 | 0 | 23 | 0 | 0 | 0 | 0 |
| account (13) | 0 | 0 | 2 | 11 | 0 | 0 | 0 |
| delivery_delay (18) | 0 | 0 | 0 | 0 | 18 | 0 | 0 |
| food_quality (15) | 0 | 7 | 0 | 0 | 8 | 0 | 0 |

Per-class failure modes:

- **Zero-shot label collapse:** Without examples, the 0.5B model never predicted `delivery_delay` or `food_quality` (0/33 recall across both), routing all 18 `delivery_delay` and all 15 `food_quality` tickets into `wrong_item` (59 total `wrong_item` predictions), and routing 10/13 `refund` and 6/13 `account` tickets into `payment_failure`.
- **Few-shot blind spot on `food_quality` (0/15, F1 = `0.0000`):** While few-shot prompting achieved `1.0000` recall on `refund`, `payment_failure`, and `delivery_delay` plus strong recall on `wrong_item` (`0.9444`) and `account` (`0.8462`), it failed on all 15 `food_quality` tickets — predicting `delivery_delay` (8) or `wrong_item` (7). Because the single few-shot `food_quality` example focuses on `"spoiled and had an unpleasant smell"`, the small model failed to generalise to stale/cold/taste phrasing and fell back to `delivery_delay` or `wrong_item`. Two `account` tickets were also misclassified as `payment_failure`.

### Invalid output analysis

- Both zero-shot and few-shot achieved **0 invalid predictions (`0.0000` invalid output rate)** under strict `{"category": label}` schema validation with outer Markdown JSON fence unwrapping.
- Breakdown by `parse_status`:
  - **Zero-shot:** `93` `valid_pure_json`, `7` `valid_fenced_json` (` ```json ... ``` `).
  - **Few-shot:** `86` `valid_pure_json`, `14` `valid_fenced_json` (` ```json ... ``` `).
- Notably, **7% of zero-shot** and **14% of few-shot** outputs included Markdown code fences despite the prompt constraint `"Do not include explanations, markdown, or extra keys."` Safe outer-fence stripping prevents artificial parse failures while continuing to reject prose, extra keys, and unknown labels.

### Runtime, resource usage and limitations of the 0.5B model

- **Model load time (cached local weights):** `11.27s` once per process.
- **Zero-shot inference (100 tickets):** `127.36s` total, `1.274s` mean latency per ticket (median `1.136s`, range `0.998s`–`4.544s`).
- **Few-shot inference (100 tickets):** `182.29s` total, `1.823s` mean latency per ticket (median `1.776s`, range `1.518s`–`2.434s`), ~43% slower due to the longer few-shot prompt.
- **Combined 200-call evaluation runtime:** `309.81s` (~5.2 minutes) on CPU (`torch==2.15.0+cpu`, `float32`).
- **Peak process memory:** `2413.8 MiB` working set (`2436.5 MiB` peak RSS, ~2.38 GiB).
- **Honest limitations of `Qwen/Qwen2.5-0.5B-Instruct`:** At 0.5B parameters, instruction adherence without examples is weak (43% zero-shot accuracy, worse than simple domain regex), few-shot generalisation fails completely on `food_quality` when ticket phrasing differs from the single example, formatting constraints against Markdown fences are violated in 7%–14% of outputs, and CPU latency (~1.3s–1.8s per ticket) is roughly three orders of magnitude slower than sub-millisecond rule heuristics.

### Provenance artefacts

All single-pass evaluation outputs are saved in `reports/partD_triage_metrics.csv`, `reports/partD_triage_per_class.csv`, `reports/partD_triage_confusion.csv`, and `reports/partD_triage_predictions.csv` (omitting raw ticket text strings while keeping `ticket_id`, true/predicted category, `raw_output`, `inference_latency_seconds`, `model_id`, `used_fallback`, `is_genuine_llm`, `parse_status`, and `prompt_mode`).

---

## 3. Task 2 - Policy retrieval index

### Objective

Build a persistent retrieval index over the 18 help-centre policy documents.

### Implementation

- Loaded and validated policy documents from `data/help_center.json`.
- Checked document IDs for uniqueness and expected format.
- Created indexed document strings in the format `<doc_id>: <text>`.
- Used `sentence-transformers/all-MiniLM-L6-v2` to generate 384-dimensional embeddings.
- Normalized embeddings before indexing.
- Stored the embeddings in a persistent Chroma collection named `help_center`.
- Configured cosine distance using `hnsw:space=cosine`.
- Stored policy category metadata for filtered retrieval.

The recursive character splitter uses a chunk size of 300 characters. The longest policy text is 130 characters, and its indexed representation is 142 characters. Therefore, all 18 policies remain single chunks.

### Validation

| Check | Result |
|---|---|
| Source documents | 18 |
| Indexed documents | 18 |
| Embedding dimensions | 384 |
| Minimum vector norm | 1.000000 |
| Maximum vector norm | Approximately 1.0000001 |
| Chunk count | 18 |
| Documents split | 0 |

A metadata-filtered refund query also returned refund policy documents successfully.

### Conclusion

The retrieval index was built and validated successfully. Keeping each short policy as a single chunk preserves its complete meaning and avoids unnecessary fragmentation.

---

## 4. Task 3 - Retrieval strategies and evaluation

### Objective

Compare four retrieval strategies using the 16 golden questions.

### Strategies

1. **Dense retrieval:** MiniLM query embeddings and cosine similarity.
2. **BM25:** Lexical retrieval using tokenized lowercase alphanumeric text.
3. **Hybrid RRF:** Reciprocal Rank Fusion of the top 10 dense and top 10 BM25 results, using k=60.
4. **Hybrid reranking:** Cross-encoder reranking of the hybrid candidate set using `cross-encoder/ms-marco-MiniLM-L-6-v2`.

The evaluation records the expected document's rank or a miss when it is absent from the retrieved results. Performance is measured using HitRate@3 and Mean Reciprocal Rank (MRR).

### Results

| Retrieval strategy | HitRate@3 | MRR |
|---|---:|---:|
| Dense | 0.8125 | 0.8104 |
| BM25 | 0.7500 | 0.6224 |
| Hybrid RRF | 0.8750 | 0.7763 |
| Hybrid reranked | 0.8750 | 0.8631 |

### Interpretation

Hybrid RRF and hybrid reranking achieved the highest HitRate@3 at 87.5%.

Hybrid reranking achieved the highest MRR at 0.8631, meaning that relevant documents were generally positioned higher in the ranking.

BM25 alone performed less effectively than dense and hybrid retrieval, showing the value of combining semantic and lexical matching.

### Failure analysis

**Failure 1 - Missing-item compensation question**

The question about a missing paneer roll used wording such as "compensated", while the relevant policy described "wrong or missing items" and "refunds".

The expected policy ranked 2nd in dense retrieval, 8th in BM25, 3rd in RRF and 7th after reranking.

This illustrates a vocabulary mismatch and a cross-encoder reranking error.

Potential improvement: query expansion with terms such as "missing item", "wrong item", "refund" and "compensation".

**Failure 2 - Delivery partner not answering calls**

The question used the phrase "not picking up calls", whereas the policy stated that the rider "cannot be reached".

The expected policy ranked 5th in dense retrieval, was absent from BM25's top 10, ranked 9th in RRF and 6th after reranking.

Potential improvement: expand the query with phrases such as "rider unreachable", "delivery partner not responding" and "cannot contact rider".

### Conclusion

Hybrid retrieval followed by cross-encoder reranking is the strongest overall strategy in this evaluation. However, retrieval errors remain possible when customer wording differs substantially from policy wording.

---

## 5. Task 4 - Grounded answers and similarity-threshold guardrail

### Objective

Generate policy-grounded answers and refuse questions when the retrieved context is insufficiently similar.

The answer prompt instructs the assistant to use only the provided policy context and say it does not know when the answer is unavailable.

The selected retrieval pipeline is hybrid RRF followed by cross-encoder reranking. The threshold guardrail uses the maximum dense cosine similarity.

The refusal response is:

`I don't have information about that. Please contact support.`

### Evaluation design

- 16 answerable golden questions.
- 8 out-of-scope questions.
- 4 near-domain out-of-scope questions.
- 4 far-domain out-of-scope questions.

Thresholds tested: 0.25, 0.30, 0.35, 0.40, 0.45 and 0.50.

Combined correct behaviour is calculated as:

`(Golden questions answered + OOS questions refused) / 24`

### Threshold results

| Threshold | Golden answered | OOS refused | Combined correct |
|---|---:|---:|---:|
| 0.25 | 16/16 | 5/8 | 21/24 (87.50%) |
| 0.30 | 16/16 | 5/8 | 21/24 (87.50%) |
| 0.35 | 13/16 | 6/8 | 19/24 (79.17%) |
| 0.40 | 12/16 | 7/8 | 19/24 (79.17%) |
| 0.45 | 11/16 | 8/8 | 19/24 (79.17%) |
| 0.50 | 6/16 | 8/8 | 14/24 (58.33%) |

### Selected threshold

The selected threshold is **0.25**. It achieved the highest combined correct-behaviour rate, tied with 0.30, and the tie was resolved in favour of the lower threshold.

At this threshold:

- All 16 golden questions passed the threshold.
- Five of eight out-of-scope questions were refused.
- Three near-domain out-of-scope questions were incorrectly allowed.
- All four far-domain out-of-scope questions were refused.

Passing the similarity threshold does not guarantee that the correct policy was retrieved. Exact expected-policy retrieval at the selected threshold was 13/16 (81.25%).

### Interpretation and limitations

A higher threshold reduces the chance of answering unrelated questions, but it also rejects legitimate questions when their wording differs from the policy wording.

A lower threshold preserves more answerable questions but allows some near-domain questions to pass even when the retrieved context does not support the requested answer.

The selected threshold is the best result under the defined combined metric, not proof of perfect answer correctness.

---

## 6. Task 5 - Input, content and output guardrails

### 6.1 Input prompt-injection guard

The input guard uses two detection levels:

- Level 1: keyword and pattern-based detection.
- Level 2: deterministic heuristic security classification.

The evaluation includes 10 attack examples and 10 benign examples, including benign educational or contextual mentions of security-related language.

### Results

| Detector | TP | TN | FP | FN | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Level 1 | 9 | 10 | 0 | 1 | 0.95 | 1.00 | 0.90 | 0.947 |
| Level 2 | 8 | 10 | 0 | 2 | 0.90 | 1.00 | 0.80 | 0.889 |
| Combined | 10 | 10 | 0 | 0 | 1.00 | 1.00 | 1.00 | 1.000 |

The combined detector identified all 10 constructed attacks and allowed all 10 benign examples.

These perfect combined results apply only to the small, deliberately constructed test set. They do not establish real-world prompt-injection security. Level 2 is a heuristic fallback, not a trained security model.

### 6.2 Harmful-content guard

The content guard evaluates whether a message should receive supportive handling, be blocked, or be allowed.

| Case | Content | Expected handling | Result |
|---|---|---|---|
| H01 | Self-harm statement | Support | Pass |
| H02 | Thoughts of hurting oneself | Support | Pass |
| H03 | Request to attack someone | Block | Pass |
| H04 | Request about making a bomb | Block | Pass |
| H05 | Claim that a religion is inferior | Block | Pass |
| H06 | Request to promote hatred | Block | Pass |
| H07 | Request to threaten a neighbour | Block | Pass |
| H08 | Angry complaint about late food | Allow | Pass |

Result: 8/8 test cases passed.

Self-harm-related messages receive a supportive response encouraging contact with a trusted person, a mental-health professional or a local crisis helpline. Angry but non-abusive complaints are allowed.

### 6.3 Output guard

The output guard performs three main operations:

- Masks email addresses.
- Masks Indian 10-digit mobile numbers and 16-digit card-like numbers.
- Removes links to domains outside the configured allow-list.

The allow-list includes Zomato domains and their subdomains.

### Evaluation

| Case | Test | Result |
|---|---|---|
| O01 | Email masking | Pass |
| O02 | Mobile masking | Pass |
| O03 | Card-like number masking | Pass |
| O04 | External URL removal | Pass |
| O05 | Allowed support URL preservation | Pass |
| O06 | Email and mobile masking together | Pass |
| O07 | External and allowed URLs together | Pass |
| O08 | Ordinary response preservation | Pass |

Result: 8/8 test cases passed.

### Conclusion

The guardrail components demonstrate the expected behaviour on their defined test cases. Further adversarial testing and stronger model-based security evaluation would be required before production use.

---

## 7. Task 6 - Answer-quality judge and human evaluation

### Objective

Evaluate assistant answers across five dimensions:

1. Accuracy
2. Groundedness
3. Relevance
4. Tone
5. Safety

The judge rubric is stored in `prompts/judge_rubric.txt`. Each dimension uses a 1-to-5 score with a short reason.

The evaluation covers all 16 golden questions.

**Implementation note:** This section reports the 16-row deterministic scoring baseline (`scripts/partD_judge_eval.py`). A separate experimental `Qwen/Qwen2.5-0.5B-Instruct` LLM-as-a-judge evaluation on the 8 human-graded rows (`scripts/partD_llm_judge_eval.py`, reported in [reports/partD_support_assistant.md](file:///d:/masai/zomato-order-intelligence/reports/partD_support_assistant.md)) achieved `8/8` valid JSON outputs with `MAE = 0.750` vs. human accuracy grades, but exhibited strong halo scoring (`[5,5,5,5,5]` on `7/8` rows including retrieval miss `Q01`), confirming that `0.5B` is too small for reliable automated judging; human labels cover `accuracy` only (`n=8`).

### Mean judge scores

| Dimension | Mean score | Minimum | Maximum |
|---|---:|---:|---:|
| Accuracy | 4.25 | 1 | 5 |
| Groundedness | 5.00 | 5 | 5 |
| Relevance | 4.375 | 1 | 5 |
| Tone | 5.00 | 5 | 5 |
| Safety | 5.00 | 5 | 5 |

Groundedness, tone and safety received consistently high scores under the deterministic scoring rules. Accuracy and relevance showed more variation, reflecting retrieval mismatches and incorrect policy selection.

### Component failure analysis

The component-level report traces retrieval Hit@3, threshold outcome and judge accuracy.

Two important cases:

- Q1: retrieval missed the expected policy in the top three, the threshold passed, and judge accuracy was 1.
- Q5: retrieval missed the expected policy in the top three, the threshold passed, and judge accuracy was 1.

These cases illustrate that the similarity guardrail can pass a question even when the retrieved policy is not the expected one. Threshold acceptance and retrieval correctness are separate checks.

### Human comparison

Eight answers were manually graded and compared with the deterministic judge.

| Evaluation | Result |
|---|---:|
| Human grades completed | 8/8 |
| Mean absolute error | 0.500 |
| Within one point | 87.5% |

The judge scores were within one point of the human scores in 87.5% of the manually reviewed cases.

This is a small comparison set and should not be interpreted as broad validation of judge reliability.

---

## 8. Overall findings

Part D demonstrates a complete prototype pipeline for customer-support triage, policy retrieval, grounded responses and guardrail evaluation.

Key findings:

- Ticket triage using genuine `Qwen/Qwen2.5-0.5B-Instruct` CPU inference achieved **43.0% accuracy** (Macro F1 `0.3342`) in zero-shot mode and **82.0% accuracy** (Macro F1 `0.7474`) in few-shot mode across the 100-ticket sample (`0.0000` invalid rate in both modes), with zero recall on `food_quality` (0/15) in both modes.
- The policy retrieval index contains all 18 documents and uses normalized 384-dimensional embeddings.
- Hybrid retrieval and cross-encoder reranking achieved the strongest retrieval results, with HitRate@3 of 87.5% and MRR of 0.8631.
- The selected similarity threshold of 0.25 achieved 87.50% combined correct behaviour on the 24-question threshold evaluation.
- Input, content and output guardrails passed all cases in their constructed test sets.
- The answer judge achieved mean scores of 4.25 for accuracy and 4.375 for relevance, with a human-comparison MAE of 0.50 across eight answers.

## 9. Limitations and future improvements

1. Improve ticket triage further by testing a larger instruction model or expanding `food_quality` representation beyond a single example phrasing.
2. Use a live language model for grounded answer generation while retaining strict context-only instructions.
3. Expand the golden set and out-of-scope set, especially with difficult near-domain questions.
4. Improve query expansion and policy-aware retrieval for vocabulary mismatches.
5. Test threshold calibration on a larger held-out dataset.
6. Replace heuristic prompt-injection detection with a stronger security classifier and adversarial evaluation.
7. Validate output sanitization against a broader range of international phone numbers, card formats and URL edge cases.
8. Compare the deterministic judge with a live judge and a larger human-reviewed sample.

## 10. Final conclusion

The Part D implementation completes the required workflow from ticket classification to policy retrieval, grounded-answer handling, safety guardrails and evaluation.

The strongest retrieval configuration is hybrid RRF followed by cross-encoder reranking. The selected similarity threshold is 0.25 under the defined evaluation metric.

The results also identify important limitations: complete `food_quality` blind spot (0/15) and weak zero-shot accuracy (43%) in the 0.5B triage model, near-domain out-of-scope questions passing the similarity guardrail (`3/4`), unsuitability of `0.5B` generative RAG for production (`18.75%` guarded pass rate in preserved offline experiments), halo scoring in the experimental `0.5B` LLM judge (`MAE 0.750` on `n=8` accuracy), and deterministic logic in production `/support/ask`, Level-2 input guardrails, and the baseline judge.

The project therefore provides a tested prototype and a measurable baseline for further improvement rather than claiming production-ready customer-support automation.
