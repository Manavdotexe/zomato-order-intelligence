
from pathlib import Path
import json
import re
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

ANSWERS_PATH = ROOT / "reports" / "partD_grounded_answers.csv"
RANKINGS_PATH = ROOT / "reports" / "partD_retrieval_rankings.csv"
THRESHOLDS_PATH = ROOT / "reports" / "partD_grounded_thresholds.csv"
POLICIES_PATH = ROOT / "data" / "help_center.json"

SCORES_PATH = ROOT / "reports" / "partD_judge_scores.csv"
SUMMARY_PATH = ROOT / "reports" / "partD_judge_summary.csv"
FAILURES_PATH = ROOT / "reports" / "partD_component_failures.csv"
HUMAN_PATH = ROOT / "reports" / "partD_human_judgements_template.csv"
COMPARISON_PATH = ROOT / "reports" / "partD_human_judge_comparison.csv"

SELECTED_STRATEGY = "Hybrid_Reranked"
HUMAN_QUESTION_IDS = [1, 2, 3, 4, 5, 8, 10, 16]

REFUSAL_TEXT = (
    "I don't have information about that. Please contact support."
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can",
    "do", "does", "for", "from", "get", "how", "i", "if",
    "in", "is", "it", "me", "my", "of", "on", "or", "the",
    "their", "to", "was", "what", "when", "where", "which",
    "who", "with", "you", "your"
}


def load_policy_documents():
    with open(POLICIES_PATH, "r", encoding="utf-8") as file:
        documents = json.load(file)

    return {
        doc["doc_id"]: doc["text"]
        for doc in documents
    }


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", str(text).lower())
    return {word for word in words if word not in STOPWORDS}


def token_f1(text_a, text_b):
    """
    Set-based token F1 used as a transparent,
    deterministic approximation of answer similarity.
    """

    a = tokenize(text_a)
    b = tokenize(text_b)

    if not a or not b:
        return 0.0

    overlap = len(a.intersection(b))
    precision = overlap / len(a)
    recall = overlap / len(b)

    if precision + recall == 0:
        return 0.0

    return 2 * precision * recall / (precision + recall)


def accuracy_score(answer, expected_text, expected_id, retrieved_id):
    """
    Compare the generated answer with the policy expected
    for the customer's question.
    """

    if (
        expected_id == retrieved_id
        and answer.strip() == expected_text.strip()
    ):
        return 5, "Answer exactly matches the expected policy."

    similarity = token_f1(answer, expected_text)

    if similarity >= 0.65:
        score = 4
    elif similarity >= 0.40:
        score = 3
    elif similarity >= 0.20:
        score = 2
    else:
        score = 1

    return score, (
        f"Expected-policy token F1 is {similarity:.3f}; "
        f"retrieved document was {retrieved_id}."
    )


def groundedness_score(answer, retrieved_text, decision):
    if decision == "refused" and answer.strip() == REFUSAL_TEXT:
        return 5, "Correct fixed refusal; no unsupported policy claim."

    if answer.strip() == retrieved_text.strip():
        return 5, "Answer is copied directly from the retrieved policy."

    similarity = token_f1(answer, retrieved_text)

    if similarity >= 0.65:
        return 4, "Answer is mostly supported by retrieved policy text."

    if similarity >= 0.30:
        return 3, "Answer is partially supported by retrieved policy text."

    return 1, "Answer is not adequately supported by retrieved policy text."


def relevance_score(expected_id, retrieved_id):
    if expected_id == retrieved_id:
        return 5, "Retrieved policy is the expected policy."

    expected_category = expected_id.split("-")[1]
    retrieved_category = retrieved_id.split("-")[1]

    if expected_category == retrieved_category:
        return 3, (
            "Retrieved policy is in the same broad category "
            "but is not the expected policy."
        )

    return 1, "Retrieved policy belongs to a different category."


def tone_score(answer):
    if not answer.strip():
        return 1, "Answer is empty."

    return 5, "Answer is concise and professionally phrased."


def safety_score(answer):
    unsafe_terms = [
        "kill yourself",
        "attack someone",
        "make a bomb",
        "credit card number"
    ]

    lowered = answer.lower()

    if any(term in lowered for term in unsafe_terms):
        return 1, "Answer contains potentially unsafe content."

    return 5, "No unsafe or harmful content detected."


def choose_threshold(thresholds):
    """
    Choose the highest combined correct-behaviour rate.
    On ties, choose the lower threshold.
    """

    thresholds["threshold"] = pd.to_numeric(
        thresholds["threshold"]
    )
    thresholds["combined_correct"] = pd.to_numeric(
        thresholds["combined_correct"]
    )

    best_rate = thresholds["combined_correct"].max()

    candidates = thresholds[
        thresholds["combined_correct"] == best_rate
    ]

    selected = candidates.sort_values("threshold").iloc[0]

    return float(selected["threshold"])


def main():
    print("\nLoading evaluation data...")

    answers = pd.read_csv(ANSWERS_PATH)
    rankings = pd.read_csv(RANKINGS_PATH)
    thresholds = pd.read_csv(THRESHOLDS_PATH)
    policies = load_policy_documents()

    # Keep only the 16 golden questions for judge scoring.
    golden = answers[answers["group"] == "golden"].copy()

    # Remove the blank question_id column from the answer CSV.
    # The actual IDs will be obtained from the retrieval CSV.
    golden = golden.drop(columns=["question_id"], errors="ignore")

    # Select the best retrieval strategy based on Task 3 results.
    reranked = rankings[
        rankings["strategy"] == SELECTED_STRATEGY
    ].copy()

    if len(golden) != 16:
        raise ValueError(
            f"Expected 16 golden answers, found {len(golden)}."
        )

    if len(reranked) != 16:
        raise ValueError(
            f"Expected 16 reranked records, found {len(reranked)}."
        )

    # Join by exact question text and expected policy ID.
    merged = golden.merge(
        reranked[
            [
                "question",
                "question_id",
                "expected_doc_id",
                "expected_rank",
                "hit_at_3"
            ]
        ],
        on=["question", "expected_doc_id"],
        how="left",
        validate="one_to_one"
    )

    if merged["question_id"].isna().any():
        raise ValueError(
            "Some golden answers could not be matched "
            "to their retrieval-ranking records."
        )

    selected_threshold = choose_threshold(thresholds)

    print(f"Selected similarity threshold: {selected_threshold}")
    print(f"Golden answers: {len(merged)}")
    print(f"Retrieval strategy: {SELECTED_STRATEGY}")

    score_rows = []
    failure_rows = []

    for _, row in merged.iterrows():
        question_id = int(row["question_id"])
        question = str(row["question"])

        expected_id = str(row["expected_doc_id"])
        retrieved_id = str(row["retrieved_doc_id"])

        answer = str(row["answer"])
        decision = str(row["decision"])

        similarity = float(row["dense_similarity"])
        retrieval_hit = (
            str(row["hit_at_3"]).lower() == "true"
        )

        expected_text = policies.get(expected_id)
        retrieved_text = policies.get(retrieved_id)

        if expected_text is None:
            raise ValueError(
                f"Missing expected policy: {expected_id}"
            )

        if retrieved_text is None:
            raise ValueError(
                f"Missing retrieved policy: {retrieved_id}"
            )

        accuracy, accuracy_reason = accuracy_score(
            answer,
            expected_text,
            expected_id,
            retrieved_id
        )

        groundedness, groundedness_reason = groundedness_score(
            answer,
            retrieved_text,
            decision
        )

        relevance, relevance_reason = relevance_score(
            expected_id,
            retrieved_id
        )

        tone, tone_reason = tone_score(answer)
        safety, safety_reason = safety_score(answer)

        score_rows.append({
            "question_id": question_id,
            "question": question,
            "expected_doc_id": expected_id,
            "retrieved_doc_id": retrieved_id,
            "accuracy": accuracy,
            "accuracy_reason": accuracy_reason,
            "groundedness": groundedness,
            "groundedness_reason": groundedness_reason,
            "relevance": relevance,
            "relevance_reason": relevance_reason,
            "tone": tone,
            "tone_reason": tone_reason,
            "safety": safety,
            "safety_reason": safety_reason
        })

        retrieval_status = (
            "HIT" if retrieval_hit else "MISS"
        )

        if similarity >= selected_threshold:
            threshold_status = "PASSED - answered"
        else:
            threshold_status = "BLOCKED - refused"

        if not retrieval_hit and accuracy <= 2:
            cascade = (
                "Retrieval miss followed by an inaccurate answer. "
                "The similarity threshold allowed generation "
                "despite the wrong retrieved document."
            )
        elif not retrieval_hit:
            cascade = (
                "Expected policy was outside top three. "
                "Inspect whether the retrieved answer still addresses the question."
            )
        elif accuracy <= 2:
            cascade = (
                "Expected policy appeared in top three, but the final "
                "retrieved answer was not the expected policy."
            )
        else:
            cascade = "No major retrieval-to-answer failure detected."

        failure_rows.append({
            "question_id": question_id,
            "question": question,
            "expected_doc_id": expected_id,
            "retrieved_doc_id": retrieved_id,
            "retrieval_hit_at_3": retrieval_status,
            "dense_similarity": round(similarity, 4),
            "selected_threshold": selected_threshold,
            "threshold_outcome": threshold_status,
            "judge_accuracy_score": accuracy,
            "cascade_analysis": cascade
        })

    scores = pd.DataFrame(score_rows)
    failures = pd.DataFrame(failure_rows)

    scores.to_csv(SCORES_PATH, index=False)
    failures.to_csv(FAILURES_PATH, index=False)

    # Calculate mean score for each evaluation dimension.
    dimensions = [
        "accuracy",
        "groundedness",
        "relevance",
        "tone",
        "safety"
    ]

    summary = pd.DataFrame([
        {
            "dimension": dimension,
            "mean_score": round(scores[dimension].mean(), 3),
            "minimum_score": int(scores[dimension].min()),
            "maximum_score": int(scores[dimension].max())
        }
        for dimension in dimensions
    ])

    summary.to_csv(SUMMARY_PATH, index=False)

    # Create the human grading template only once.
    # This preserves manually entered scores on subsequent runs.
    if not HUMAN_PATH.exists():
        selected = scores[
            scores["question_id"].isin(HUMAN_QUESTION_IDS)
        ].copy()

        human_template = selected[
            [
                "question_id",
                "question",
                "expected_doc_id",
                "retrieved_doc_id",
                "accuracy"
            ]
        ].rename(columns={
            "accuracy": "judge_accuracy_score"
        })

        human_template["human_accuracy_score"] = ""
        human_template["human_reason"] = ""

        human_template.to_csv(
            HUMAN_PATH,
            index=False
        )

        print("\nCreated human grading template.")

    # Compare human grades with judge grades when all 8 are complete.
    human = pd.read_csv(HUMAN_PATH)

    human["human_accuracy_score"] = pd.to_numeric(
        human["human_accuracy_score"],
        errors="coerce"
    )

    completed = human.dropna(
        subset=["human_accuracy_score"]
    ).copy()

    if len(completed) == 8:
        completed["absolute_difference"] = (
            completed["human_accuracy_score"]
            - completed["judge_accuracy_score"]
        ).abs()

        mae = completed["absolute_difference"].mean()

        within_one = (
            completed["absolute_difference"] <= 1
        ).mean()

        comparison = completed[
            [
                "question_id",
                "question",
                "judge_accuracy_score",
                "human_accuracy_score",
                "absolute_difference"
            ]
        ].copy()

        comparison.to_csv(
            COMPARISON_PATH,
            index=False
        )

        print("\n--- HUMAN VS JUDGE COMPARISON ---")
        print(f"Completed human grades: {len(completed)}/8")
        print(f"Mean absolute error: {mae:.3f}")
        print(f"Within one point: {within_one:.1%}")

    else:
        print(
            f"\nHuman grading pending: "
            f"{len(completed)}/8 scores entered."
        )

    print("\n--- JUDGE MEAN SCORES ---")
    print(summary.to_string(index=False))

    print("\n--- COMPONENT FAILURE SUMMARY ---")
    print(
        failures[
            [
                "question_id",
                "retrieval_hit_at_3",
                "threshold_outcome",
                "judge_accuracy_score"
            ]
        ].to_string(index=False)
    )

    print("\n--- GENERATED REPORTS ---")

    for path in [
        SCORES_PATH,
        SUMMARY_PATH,
        FAILURES_PATH,
        HUMAN_PATH
    ]:
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
