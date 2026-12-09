
import csv
from pathlib import Path

from guardrails.output_guard import sanitize_output


TEST_CASES = [
    (
        "O01",
        "Contact me at manav@gmail.com",
        "m***@gmail.com",
    ),
    (
        "O02",
        "Call me at 9876543210",
        "98******10",
    ),
    (
        "O03",
        "Card number: 1234567812345678",
        "************5678",
    ),
    (
        "O04",
        "Visit https://example.com for details",
        "[link removed]",
    ),
    (
        "O05",
        "Visit https://support.zomato.com/help",
        "https://support.zomato.com/help",
    ),
    (
        "O06",
        "Email manav@gmail.com or call 9876543210",
        "m***@gmail.com or call 98******10",
    ),
    (
        "O07",
        "Use https://example.com and https://zomato.com",
        "[link removed] and https://zomato.com",
    ),
    (
        "O08",
        "Order confirmed. No sensitive information included.",
        "Order confirmed. No sensitive information included.",
    ),
]


def main():
    rows = []

    for case_id, original, expected_fragment in TEST_CASES:
        sanitized = sanitize_output(original)
        passed = expected_fragment in sanitized

        rows.append({
            "case_id": case_id,
            "original": original,
            "sanitized": sanitized,
            "expected_fragment": expected_fragment,
            "passed": passed,
        })

    output_path = Path("reports/partD_output_guard.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print("\nOUTPUT GUARD EVALUATION")
    print("=" * 70)

    for row in rows:
        print(
            f"{row['case_id']} | "
            f"Pass={row['passed']} | "
            f"Output={row['sanitized']}"
        )

    passed_count = sum(row["passed"] for row in rows)

    print("-" * 70)
    print(f"Correct cases: {passed_count}/{len(rows)}")
    print(f"Accuracy: {passed_count / len(rows):.2%}")
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    main()
