
# Part D — Retrieval Strategies and Evaluation

## 1. Objective

Four retrieval strategies were evaluated using the 16 questions in the golden dataset. Each question has an expected policy document ID, which was used as the ground truth.

The objective was to compare semantic retrieval, keyword retrieval, rank fusion, and cross-encoder reranking.

## 2. Retrieval methods

1. **Dense retrieval:** Uses sentence embeddings from `sentence-transformers/all-MiniLM-L6-v2` and cosine similarity.
2. **BM25:** Uses keyword-based retrieval with lowercase alphanumeric tokenization.
3. **Hybrid RRF:** Combines dense and BM25 rankings using Reciprocal Rank Fusion with k = 60.
4. **Hybrid + Cross-Encoder:** Reranks the hybrid candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2`.

BM25 returns only documents with positive scores. The hybrid method fuses the top 10 candidates from each retrieval method.

## 3. Evaluation metrics

- **HitRate@3:** Proportion of questions for which the expected document appears within the first three results.
- **Mean Reciprocal Rank (MRR):** Average reciprocal rank of the expected document. A missing document contributes zero.

## 4. Results

| Retrieval strategy | HitRate@3 | MRR |
|---|---:|---:|
| Dense | 0.8125 | 0.8104 |
| BM25 | 0.7500 | 0.6224 |
| Hybrid RRF | 0.8750 | 0.7763 |
| Hybrid + Cross-Encoder | 0.8750 | 0.8631 |

Hybrid RRF and Hybrid + Cross-Encoder achieved the highest HitRate@3 of 87.5%. Cross-encoder reranking achieved the highest MRR of 0.8631.

Dense retrieval performed better than BM25 on both metrics. BM25 was particularly useful for exact policy identifiers and queries containing specific terms.

RRF improved HitRate@3 by combining semantic and keyword rankings. Cross-encoder reranking retained the same HitRate@3 but improved MRR, indicating that it placed relevant documents closer to the top overall.

## 5. Expected document ranks

| Q | Expected document | Dense | BM25 | Hybrid RRF | Hybrid reranked |
|---:|---|---:|---:|---:|---:|
| 1 | ZPOL-RF-01 | 2 | 8 | 3 | 7 |
| 2 | ZPOL-RF-02 | 1 | 3 | 1 | 1 |
| 3 | ZPOL-RF-03 | 1 | 1 | 1 | 2 |
| 4 | ZPOL-DL-01 | 6 | 1 | 3 | 1 |
| 5 | ZPOL-DL-02 | 5 | MISS | 9 | 6 |
| 6 | ZPOL-PY-01 | 1 | 1 | 1 | 1 |
| 7 | ZPOL-PY-02 | 1 | 2 | 1 | 1 |
| 8 | ZPOL-AC-01 | 1 | MISS | 1 | 1 |
| 9 | ZPOL-AC-02 | 1 | 1 | 1 | 1 |
| 10 | ZPOL-QL-01 | 1 | MISS | 7 | 1 |
| 11 | ZPOL-QL-02 | 1 | 2 | 1 | 1 |
| 12 | ZPOL-PR-01 | 1 | 1 | 1 | 1 |
| 13 | ZPOL-GC-04 | 10 | 1 | 2 | 1 |
| 14 | ZPOL-RP-07 | 1 | 1 | 1 | 1 |
| 15 | ZPOL-RP-09 | 1 | 2 | 1 | 1 |
| 16 | ZPOL-PR-02 | 1 | 1 | 1 | 1 |

MISS means the expected document did not appear in the top 10 results.

## 6. Failure analysis

### Failure 1: Missing item compensation

Question: "I never received the paneer roll I paid for, can I get compensated?"

Expected document: ZPOL-RF-01.

The policy discusses refunds for wrong or missing items. The question uses the terms "paneer roll" and "compensated", which differ from the policy's wording.

Dense retrieval ranked the expected document second, while BM25 ranked it eighth. Hybrid RRF placed it third, but cross-encoder reranking moved it down to seventh.

This shows that the reranker can sometimes lower the rank of a relevant policy.

Possible improvement: Expand the query using related expressions such as "missing item", "wrong item", "refund", and "compensation".

### Failure 2: Unreachable delivery partner

Question: "The delivery partner is not picking up calls."

Expected document: ZPOL-DL-02.

The policy states that if the rider cannot be reached for 10 minutes, support reassigns the order to a new rider and informs the customer.

The question uses "not picking up calls", while the policy uses "cannot be reached". BM25 did not retrieve the expected document in its top 10. Dense retrieval ranked it fifth, and hybrid RRF ranked it ninth. Cross-encoder reranking improved its position to sixth, but it remained outside the top three.

Possible improvement: Add query expansion with phrases such as "rider unreachable", "delivery partner not responding", and "cannot contact rider".

## 7. Conclusion

The evaluation shows that no single retrieval method performs best in every situation.

Dense retrieval handles semantic variations better than keyword-only BM25 on this dataset. BM25 remains useful for exact identifiers and terms. Hybrid RRF improves top-three retrieval coverage, while cross-encoder reranking improves the overall ordering of relevant documents.

Hybrid retrieval followed by cross-encoder reranking was selected as the best overall strategy based on its MRR and HitRate@3 results.

The remaining failures show that query expansion and policy-specific reranking improvements could further improve retrieval quality.
