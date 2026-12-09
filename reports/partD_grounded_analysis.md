
# Part D - Grounded Answers and Similarity Threshold Guardrail

## 1. Objective

The objective was to build a grounded policy-answering system that retrieves relevant help-centre policies, answers using retrieved context, and refuses questions when the maximum dense cosine similarity falls below a selected threshold.

The evaluation used:
- 16 answerable golden questions.
- 8 unanswerable out-of-scope (OOS) questions.
- 4 near-domain OOS questions.
- 4 far-domain OOS questions.

## 2. Retrieval and Answering Method

The system combines three retrieval stages:

1. Dense retrieval using Sentence Transformers (`all-MiniLM-L6-v2`) and ChromaDB cosine similarity.
2. BM25 lexical retrieval using tokenized policy document IDs and text.
3. Reciprocal Rank Fusion (RRF, k=60), followed by cross-encoder reranking using `cross-encoder/ms-marco-MiniLM-L-6-v2`.

The top-ranked reranked policy document is selected as the answer context.

The threshold guardrail independently uses the maximum dense cosine similarity. If this similarity is below the configured threshold, the system returns:

"I don't have information about that. Please contact support."

Otherwise, the system returns the retrieved policy text.

**Implementation limitation:** A deterministic extractive answer stub was used instead of a generative language model. It returns the retrieved policy text directly. Therefore, this experiment evaluates retrieval, grounding through source-text extraction, and threshold-based refusal rather than generative answer quality.

## 3. Threshold Evaluation

Six similarity thresholds were evaluated on the same 24 questions.

| Threshold | Golden answered | Golden share | OOS refused | OOS refusal share | Combined correct |
|---:|---:|---:|---:|---:|---:|
| 0.25 | 16/16 | 100% | 5/8 | 62.5% | 87.5% |
| 0.30 | 16/16 | 100% | 5/8 | 62.5% | 87.5% |
| 0.35 | 13/16 | 81.25% | 6/8 | 75% | 79.17% |
| 0.40 | 12/16 | 75% | 7/8 | 87.5% | 79.17% |
| 0.45 | 11/16 | 68.75% | 8/8 | 100% | 79.17% |
| 0.50 | 6/16 | 37.5% | 8/8 | 100% | 58.33% |

Combined correct behaviour was calculated as:

(Golden questions answered + OOS questions refused) / 24

The selected threshold is **0.25**, because it achieves the highest combined correct-behaviour rate of 87.5%. Threshold 0.30 achieves the same score, so the lower threshold is selected as required.

## 4. Threshold Interpretation

### Low threshold: 0.25

- All 16 answerable golden questions pass the guardrail.
- Five of eight OOS questions are correctly refused.
- Three unanswerable near-domain questions pass the guardrail.

A low threshold improves answer coverage but allows some unsupported questions to pass.

### High threshold: 0.50

- Only six of 16 answerable questions pass.
- All eight OOS questions are correctly refused.

A high threshold improves refusal behaviour but incorrectly rejects many answerable questions.

### Selected threshold

A threshold of 0.25 provides the best combined decision score on this evaluation dataset. It prioritizes answering known policy questions while still refusing five of the eight OOS questions.

## 5. Exact Retrieval Evaluation

At the selected threshold, the reranked top document matched the expected golden document for 13 of 16 questions.

- Exact policy matches: 13/16
- Exact retrieval accuracy: 81.25%
- Incorrect top-document matches: 3/16

The three mismatches were:

| Golden question | Expected document | Retrieved document |
|---|---|---|
| Missing paneer roll and compensation | ZPOL-RF-01 | ZPOL-RP-09 |
| Cancelled-order refund question | ZPOL-RF-03 | ZPOL-RF-02 |
| Delivery partner not answering calls | ZPOL-DL-02 | ZPOL-PY-02 |

These mismatches demonstrate that passing the similarity threshold does not guarantee that the retrieved policy is the correct policy.

Potential improvements include query expansion, additional domain-specific retrieval examples, and a separate relevance check before returning a policy answer.

## 6. Near-Domain and Far-Domain OOS Evaluation

At the selected threshold of 0.25:

| OOS category | Correctly refused | Total | Refusal rate |
|---|---:|---:|---:|
| Near-domain | 1 | 4 | 25% |
| Far-domain | 4 | 4 | 100% |
| Overall | 5 | 8 | 62.5% |

All four far-domain questions were refused.

Only one of the four near-domain questions was refused. The remaining three passed the threshold because their semantic similarity to existing policy documents was sufficiently high.

This indicates that semantic similarity alone is less effective at distinguishing unsupported questions that resemble the help-centre domain.

## 7. Limitations and Future Improvements

1. The answer generator is an extractive stub, not a generative language model.
2. Similarity thresholding cannot guarantee that the selected document is relevant to the exact question.
3. Three golden questions received an incorrect top policy document.
4. Near-domain OOS questions remain challenging because they can resemble existing policies.
5. Future improvements could include query expansion, document relevance validation, and a generative model constrained to retrieved context.

## 8. Conclusion

The selected similarity threshold of 0.25 achieved an 87.5% combined correct-behaviour rate on the 24-question evaluation set.

Exact golden-document retrieval accuracy was 81.25%. Far-domain OOS refusal reached 100%, while near-domain OOS refusal was 25%.

The results demonstrate the usefulness of hybrid retrieval and similarity-based refusal, while also highlighting the limitations of semantic similarity as a standalone measure of answer correctness.

All results are based on the project's synthetic dataset and should not be interpreted as real-world Zomato performance.
