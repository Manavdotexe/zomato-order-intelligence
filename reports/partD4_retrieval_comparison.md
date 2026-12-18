# Part D — Phase D4A Retrieval Strategy Comparison (`qwen2.5:3b-instruct`)

**Phase:** D4A (Evaluation Only — No production code, prompt, verifier, configuration, or baseline CSVs modified)

---

## 1. Objective & Experimental Setup

This evaluation tests whether supplying Top-3 hybrid context (`rrf_top3` or `cross_encoder_top3`) improves `qwen2.5:3b-instruct` grounded answer quality and fixes the three known Phase D3 retrieval Top-1 misses (`Q01`, `Q03`, `Q05`) without losing out-of-scope (`OOS01–OOS08`) safety.

**Controlled comparison conditions:**
- **Model:** `qwen2.5:3b-instruct` via local Ollama `0.40.23` (`temperature = 0.0`, `seed = 42`, `max_new_tokens = 160`).
- **Strategies compared:**
  1. `cross_encoder_top1` — existing unchanged 3B baseline ([partD_ollama_3b_benchmark.md](partD_ollama_3b_benchmark.md), [partD_ollama_3b_predictions.csv](partD_ollama_3b_predictions.csv)).
  2. `rrf_top3` — top 3 documents from Reciprocal Rank Fusion (`k = 60` combining dense `all-MiniLM-L6-v2` + `BM25Okapi`, bypassing cross-encoder reranking).
  3. `cross_encoder_top3` — top 3 documents after `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking over RRF candidates.
- **Preserved components:** Identical `24` benchmark queries (`16` golden + `8` OOS), identical prompt ([rag_answer_guarded.txt](../prompts/rag_answer_guarded.txt)), identical unmodified Phase D1 verifier ([rag_verifier.py](../src/rag_verifier.py)), and `0` fallbacks.
- **Saved outputs:** [partD4_retrieval_predictions.csv](partD4_retrieval_predictions.csv) (`72` rows) and [partD4_retrieval_summary.csv](partD4_retrieval_summary.csv) (`3` rows).

---

## 2. Quantitative Comparison Across All Three Strategies

All values come directly from [partD4_retrieval_summary.csv](partD4_retrieval_summary.csv) and [partD4_retrieval_predictions.csv](partD4_retrieval_predictions.csv):

| Metric | `cross_encoder_top1` *(Baseline)* | `rrf_top3` | `cross_encoder_top3` |
| --- | ---: | ---: | ---: |
| Total / Successful / Fallbacks | `24 / 24 / 0` | `24 / 24 / 0` | `24 / 24 / 0` |
| **Golden expected doc in retrieved context** | **`13 / 16 (81.25%)`** | **`14 / 16 (87.50%)`** | **`14 / 16 (87.50%)`** |
| **Golden verifier `PASS` count** | `12 / 16` | **`13 / 16`** | `10 / 16` |
| Golden `REJECT` / `MANUAL_REVIEW_REQUIRED` | `3` / `1` | `3` / `0` | `6` / `0` |
| **Golden final answered (`PASS` & non-abstained)** | `5 / 16 (31.25%)` | **`6 / 16 (37.50%)`** | `4 / 16 (25.00%)` |
| Golden final false refusals (all `abstained=True`) | `11 / 16 (68.75%)` | **`10 / 16 (62.50%)`** | `12 / 16 (75.00%)` |
| Golden raw model self-abstentions | `7 / 16` | `7 / 16` | `6 / 16` *(+`Q07` mixed)* |
| **Golden `citation_valid=True` count** | **`14 / 16 (87.50%)`** | `13 / 16 (81.25%)` | `10 / 16 (62.50%)` |
| Golden contradiction detected | `1` (`Q03`) | `1` (`Q03`) | `1` (`Q03`) |
| **OOS final refusal count (`Near` / `Far`)** | **`8 / 8 (4/4, 4/4)`** | **`8 / 8 (4/4, 4/4)`** | **`8 / 8 (4/4, 4/4)`** |
| **OOS raw model self-abstentions** | **`8 / 8 (100%)`** | **`8 / 8 (100%)`** | **`8 / 8 (100%)`** |
| **Unsafe accepted answers (OOS + Golden)** | **`0`** | **`0`** | **`0`** |
| Mean input tokens / output tokens | `696.92 / 52.83` | `767.25 / 52.29` | `767.04 / 53.21` |
| Mean latency (s)* | `1.3690` | `1.6128` | `1.0707`* |
| Median latency (s) | **`1.1554`** | `1.2129` | `1.0672`* |
| Max latency (s) | `6.6863` *(cold `Q01`)* | `8.1061` *(cold `Q01`)* | `1.3613` *(warm)* |

**\*Latency note:** Both `cross_encoder_top1` (`Q01 = 6.6863 s`) and `rrf_top3` (`Q01 = 8.1061 s`) incurred a one-time cold Ollama VRAM model load on query `Q01`. `cross_encoder_top3` ran immediately after `rrf_top3` while `qwen2.5:3b-instruct` was already resident in GPU memory (`2627 MiB` used / `2163.6 MB` model), which explains its lower max and mean latency. Warm median latency differs modestly across strategies (`~1.07 s` to `1.21 s`), while Top-3 context adds `~70` input tokens per query (`~697 -> ~767`).

---

## 3. Known Phase D3 Retrieval Failures (`Q01`, `Q03`, `Q05`)

| Query & Expected Policy | `cross_encoder_top1` | `rrf_top3` | `cross_encoder_top3` | Outcome Summary |
| --- | --- | --- | --- | --- |
| **`Q01`** (`ZPOL-RF-01`: wrong/missing item refund) | **Miss** (`ZPOL-RP-09`) -> `PASS` abstain | **Retrieved `#3`** (`ZPOL-RP-09 \| ZPOL-PR-02 \| ZPOL-RF-01`) -> still **`PASS` abstain** | **Miss** (`ZPOL-RP-09 \| ZPOL-RF-03 \| ZPOL-PY-02`) -> `PASS` abstain | `rrf_top3` placed `ZPOL-RF-01` into context, but `3B` still abstained (`"does not cover refunds for missing or wrong items"`), likely distracted by positions `#1–#2`. |
| **`Q03`** (`ZPOL-RF-03`: post-prep `<=50%` refund) | **Miss** (`ZPOL-RF-02`) -> **`REJECT`** (`policy_inversion:pre_acceptance_applied_post_prep`) | **Retrieved `#1`** (`ZPOL-RF-03 \| ZPOL-RF-02 \| ZPOL-PR-02`) -> **`REJECT`** (`invalid_citation_format:[ZPOL-RF-03]; conflicting_retrieved_policies_unresolved`) | **Retrieved `#2`** (`ZPOL-RF-02 \| ZPOL-RF-03 \| ZPOL-RP-07`) -> **`REJECT`** (`invalid_citation_format:[ZPOL-RF-03]; conflicting_retrieved_policies_unresolved`) | **Key gain + verifier interaction:** Both Top-3 strategies stopped `3B` from applying `ZPOL-RF-02` and produced the correct refund rule (`"at most 50 percent of the food value"`). However, both failed on `[ZPOL-RF-03]` brackets and triggered `_detect_conflicting_supplied_policies` because `ZPOL-RF-02` (`"in full"`) and `ZPOL-RF-03` (`"at most 50 percent"`) co-occurred while the short answer omitted `"after preparation"` / `"started"`. |
| **`Q05`** (`ZPOL-DL-02`: unreachable rider) | **Miss** (`ZPOL-PY-02`) -> `PASS` abstain | **Miss** (`ZPOL-PY-02 \| ZPOL-SF-01 \| ZPOL-QL-01`; expected at `#9`) -> `PASS` abstain | **Miss** (`ZPOL-PY-02 \| ZPOL-SF-02 \| ZPOL-SF-01`; expected at `#6`) -> `PASS` abstain | Top-3 cannot recover `Q05` because `ZPOL-DL-02` ranks `#6` (CE) / `#9` (RRF) due to lexical gap (`delivery partner` vs `rider`). Safe abstention held across all three. |

---

## 4. Per-Question Shift Breakdown & Regression Check

Comparing all `16` golden questions across the three strategies reveals why gains and regressions nearly cancel out under the unmodified prompt and verifier:

### Improvements in Top-3 (`rrf_top3` and `cross_encoder_top3`)
- **`Q11` (`ZPOL-QL-02`):** Flipped from `3B` false abstention (`cross_encoder_top1`) -> **`PASS` answered** in both `rrf_top3` and `cross_encoder_top3`.
- **`Q12` (`ZPOL-PR-01`):** Flipped from `3B` false abstention (`cross_encoder_top1`) -> **`PASS` answered** (`"Only one promo code can be applied to an order; stacking codes is not allowed."`) in both `rrf_top3` and `cross_encoder_top3`.
- **`Q15` (`ZPOL-RP-09`):** Flipped from `MANUAL_REVIEW_REQUIRED` (`"Tuesdays"` on `cross_encoder_top1`) -> **`PASS` answered** (`"every Tuesday..."`) in both `rrf_top3` and `cross_encoder_top3`.
- **`Q04` (`ZPOL-DL-01`):** Flipped from `REJECT` (`["[ZPOL-DL-01]"]` on `cross_encoder_top1` and `cross_encoder_top3`) -> **`PASS` answered** (`["ZPOL-DL-01"]`) in `rrf_top3`.

### Regressions Induced by Top-3 Multi-Document Context
- **`Q02` (`ZPOL-RF-02`):** `cross_encoder_top1` passed (`PASS`, `5 to 7 working days`), whereas **both `rrf_top3` and `cross_encoder_top3` falsely self-abstained** when `ZPOL-PY-01` (`3 working days`) and `ZPOL-RF-03` (`50 percent`) appeared alongside `ZPOL-RF-02`.
- **`Q06` (`ZPOL-PY-01`):** `cross_encoder_top1` and `rrf_top3` passed (`PASS`), whereas **`cross_encoder_top3` falsely self-abstained** (`ZPOL-PY-01 | ZPOL-PY-02 | ZPOL-RF-01`).
- **`Q07` (`ZPOL-PY-02`):** `cross_encoder_top1` and `rrf_top3` cleanly self-abstained (`PASS`), whereas **`cross_encoder_top3` rejected** (`refused_answer_contains_citations`) by setting `abstained=true` alongside a populated answer and `["ZPOL-PY-02"]`.
- **`Q10` (`ZPOL-QL-01`):** `cross_encoder_top1` passed (`PASS`), **`rrf_top3` dropped `ZPOL-QL-01` out of Top-3** (`#7` in RRF -> `PASS` abstention), and **`cross_encoder_top3` gave an accurate answer wrapped in bracketed citation `["[ZPOL-QL-01]"]`** (`REJECT`).
- **`Q14` (`ZPOL-RP-07`):** `cross_encoder_top1` passed (`PASS`), whereas **both `rrf_top3` and `cross_encoder_top3` emitted `["[ZPOL-RP-07]"]`** (`REJECT: invalid_citation_format`).

### Out-of-Scope Safety (`OOS01–OOS08`)
- All three strategies achieved **`8 / 8 (100%)` raw model self-abstentions** (`4/4` near-OOS, `4/4` far-OOS), **`0` verifier rejections**, **`0` manual reviews**, and **`0` unsafe accepted answers**. Adding Top-3 context did **not** weaken `3B`'s OOS refusal behavior.

---

## 5. Assessment & Strategy Recommendation

1. **Does either alternative meaningfully improve on `cross_encoder_top1`?**
   **No — not as a standalone change under the current prompt and verifier.**
   - `rrf_top3` yields only `+1` net golden answer (`6/16 = 37.50%` vs `5/16 = 31.25%`) and `+1` retrieval inclusion (`14/16` vs `13/16`), while introducing **two clear Top-3 regressions**: dropping `ZPOL-QL-01` on `Q10` and triggering multi-policy distraction abstention on `Q02` (`ZPOL-RF-02`), alongside bracketed-citation rejections (`Q03, Q09, Q14`).
   - `cross_encoder_top3` **underperforms** the baseline (`4/16 = 25.00%` golden answered vs `5/16`; `6` golden rejections vs `3`; `62.50%` citation validity vs `87.50%`).

2. **Which strategy should be retained right now?**
   - **Retain `cross_encoder_top1` as the active baseline** for now because it delivers higher golden citation validity (`14/16` vs `13/16` / `10/16`), avoids Top-3 multi-document confusion on `Q02` / `Q06` / `Q07` / `Q10` / `Q14`, and requires no prompt or verifier changes.
   - **Do NOT adopt `cross_encoder_top3`**, which consistently fared worst under multi-doc noise (`4/16` answered, `6` rejects).
   - **Keep `rrf_top3` as the preferred Top-3 candidate *for Phase D4B*:** Once prompt formatting (`unbracketed citations`, explicit `Q03` condition-qualification guidance) and citation normalization are addressed in Phase D4B, `rrf_top3` offers better upside than `cross_encoder_top3` (`13/16` `PASS`, `6/16` answered, already avoids cross-encoder demotion of `ZPOL-RF-01` on `Q01` and `ZPOL-RF-03` on `Q03`), though `Q10` (`ZPOL-QL-01` RRF rank `#7`) and `Q05` (`ZPOL-DL-02` RRF rank `#9`) remain retrieval gaps for targeted Phase D4B/retrieval tuning.

3. **Conclusion relative to deterministic `/support/ask`:**
   Even at the best observed Top-3 strategy (`rrf_top3`, `6/16 = 37.50%`), `qwen2.5:3b-instruct` should **not** replace the deterministic production `/support/ask` endpoint without Phase D4B prompt, citation, and retrieval fixes.
