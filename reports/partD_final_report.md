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

**Implementation note:** Some language-model-dependent components use deterministic fallback implementations. In particular, ticket classification, answer generation and answer judging use deterministic logic rather than a live generative LLM. Results should therefore be interpreted as evaluation of the implemented pipeline and fallback behaviour, not as evidence of live LLM performance.

---

## 2. Task 1 - Prompt-engineered ticket triage

### Objective

Classify support tickets into exactly one of six categories:

- refund
- wrong_item
- payment_failure
- account
- delivery_delay
- food_quality

Two prompt files were prepared:

- `prompts/triage_zero_shot.txt`
- `prompts/triage_few_shot.txt`

Both specify the assistant role, classification task, allowed labels and JSON-only output format. The few-shot prompt includes six examples, one for each category.

The evaluation uses the same 100-ticket sample for both prompts, selected using `random_state=42`. The script also checks that few-shot example texts do not overlap with evaluation ticket texts.

### Results

| Metric | Zero-shot | Few-shot |
|---|---:|---:|
| Accuracy | 0.6000 | 0.6000 |
| Invalid output rate | 0.0000 | 0.0000 |

Both approaches achieved 60% accuracy. There was no measurable improvement from the few-shot prompt in this implementation because the classifier uses the same deterministic fallback logic for both prompt configurations.

### Per-class results

| Category | Precision | Recall | F1 |
|---|---:|---:|---:|
| refund | 1.00 | 1.00 | 1.00 |
| wrong_item | 1.00 | 0.28 | 0.43 |
| payment_failure | 1.00 | 0.09 | 0.16 |
| account | 0.25 | 1.00 | 0.39 |
| delivery_delay | 1.00 | 0.89 | 0.94 |
| food_quality | 1.00 | 0.73 | 0.85 |

Macro precision: 0.87
Macro recall: 0.66
Macro F1: 0.63

### Confusion analysis

The classifier correctly identified all refund tickets and most delivery-delay and food-quality tickets.

The largest errors occurred when wrong-item and payment-failure tickets were classified as account tickets. This indicates that the deterministic fallback rules do not adequately distinguish some categories.

### Conclusion

The implementation produces valid structured output, but classification quality is uneven across categories. A trained classifier or actual LLM-based classification with a controlled evaluation would be a useful improvement.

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

**Implementation note:** The current judge uses deterministic scoring logic rather than a live LLM judge. Its results should be treated as a baseline evaluation.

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

- Ticket triage achieved 60% accuracy, with weak recall for wrong-item and payment-failure categories.
- The policy retrieval index contains all 18 documents and uses normalized 384-dimensional embeddings.
- Hybrid retrieval and cross-encoder reranking achieved the strongest retrieval results, with HitRate@3 of 87.5% and MRR of 0.8631.
- The selected similarity threshold of 0.25 achieved 87.50% combined correct behaviour on the 24-question threshold evaluation.
- Input, content and output guardrails passed all cases in their constructed test sets.
- The answer judge achieved mean scores of 4.25 for accuracy and 4.375 for relevance, with a human-comparison MAE of 0.50 across eight answers.

## 9. Limitations and future improvements

1. Replace deterministic ticket classification with a trained classifier or actual LLM-based classifier and evaluate both prompts under the same model.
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

The results also identify important limitations: ticket-category confusion, near-domain out-of-scope questions passing the similarity guardrail, and reliance on deterministic fallbacks for several language-model-dependent components.

The project therefore provides a tested prototype and a measurable baseline for further improvement rather than claiming production-ready customer-support automation.
