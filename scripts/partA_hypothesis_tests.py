
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats


# =========================================================
# STEP 1: LOAD IMPUTED TRAINING DATA
# =========================================================

df = pd.read_csv("data/train_imputed.csv")

print("Training dataset shape:", df.shape)

ALPHA = 0.05
RANDOM_STATE = 42

report = []

def add(text=""):
    report.append(str(text))


def fmt(value):
    return f"{value:.6g}"


# =========================================================
# TEST 1: NORMALITY AND WEATHER COMPARISON
# =========================================================

clear = (
    df.loc[df["weather"] == "clear", "delivery_time_min"]
    .sample(n=500, random_state=RANDOM_STATE)
)

rain = (
    df.loc[df["weather"] == "rain", "delivery_time_min"]
    .sample(n=500, random_state=RANDOM_STATE)
)

shapiro_clear = stats.shapiro(clear)
shapiro_rain = stats.shapiro(rain)

clear_normal = shapiro_clear.pvalue > ALPHA
rain_normal = shapiro_rain.pvalue > ALPHA
both_normal = clear_normal and rain_normal

print("\n========== TEST 1: NORMALITY ==========")

print("Clear weather sample size:", len(clear))
print("Clear Shapiro statistic:", fmt(shapiro_clear.statistic))
print("Clear Shapiro p-value:", fmt(shapiro_clear.pvalue))
print("Clear sample appears normal:", clear_normal)

print("\nRain weather sample size:", len(rain))
print("Rain Shapiro statistic:", fmt(shapiro_rain.statistic))
print("Rain Shapiro p-value:", fmt(shapiro_rain.pvalue))
print("Rain sample appears normal:", rain_normal)


if both_normal:
    weather_test = stats.ttest_ind(
        clear,
        rain,
        equal_var=False
    )

    weather_test_name = "Welch independent two-sample t-test"

    weather_h0 = (
        "The mean delivery time under clear and rainy weather is equal."
    )

    weather_h1 = (
        "The mean delivery time under clear and rainy weather is different."
    )

    weather_interpretation = (
        "The test compares the group means."
    )

else:
    weather_test = stats.mannwhitneyu(
        clear,
        rain,
        alternative="two-sided"
    )

    weather_test_name = "Mann-Whitney U test"

    weather_h0 = (
        "The delivery-time distributions under clear and rainy weather "
        "are the same."
    )

    weather_h1 = (
        "The delivery-time distributions under clear and rainy weather "
        "are different."
    )

    weather_interpretation = (
        "The test compares the distributions, not strictly the means."
    )


weather_significant = weather_test.pvalue < ALPHA

weather_decision = (
    "Reject H0. The data provides evidence of a difference in "
    "delivery times between clear and rainy weather."
    if weather_significant
    else
    "Fail to reject H0. The data does not provide sufficient evidence "
    "of a difference in delivery times between clear and rainy weather."
)

print("\nWeather comparison method:", weather_test_name)
print("Test statistic:", fmt(weather_test.statistic))
print("p-value:", fmt(weather_test.pvalue))
print("Significant at 0.05:", weather_significant)
print("Decision:", weather_decision)


# =========================================================
# TEST 2: DELIVERY TIME ACROSS FIVE CITIES
# =========================================================

city_groups = [
    group["delivery_time_min"].values
    for _, group in df.groupby("city")
]

city_names = list(df.groupby("city").groups.keys())

if both_normal:
    city_test = stats.f_oneway(*city_groups)
    city_test_name = "One-way ANOVA"

    city_h0 = "Mean delivery time is equal across all five cities."
    city_h1 = "At least one city's mean delivery time is different."

else:
    city_test = stats.kruskal(*city_groups)
    city_test_name = "Kruskal-Wallis test"

    city_h0 = (
        "Delivery-time distributions are the same across all five cities."
    )
    city_h1 = (
        "At least one city's delivery-time distribution is different."
    )

city_significant = city_test.pvalue < ALPHA

city_decision = (
    "Reject H0. There is statistical evidence of a difference "
    "among cities. The business should investigate city-level "
    "delivery conditions."
    if city_significant
    else
    "Fail to reject H0. There is insufficient statistical evidence "
    "of a difference among cities."
)

print("\n========== TEST 2: CITY COMPARISON ==========")
print("Cities:", city_names)
print("Method:", city_test_name)
print("Test statistic:", fmt(city_test.statistic))
print("p-value:", fmt(city_test.pvalue))
print("Significant at 0.05:", city_significant)
print("Decision:", city_decision)


# =========================================================
# TEST 3: PAYMENT MODE AND CANCELLATION
# =========================================================

observed = pd.crosstab(
    df["payment_mode"],
    df["cancelled"]
)

chi2, chi_p, degrees_freedom, expected = (
    stats.chi2_contingency(observed)
)

expected_df = pd.DataFrame(
    expected,
    index=observed.index,
    columns=observed.columns
)

chi_significant = chi_p < ALPHA

chi_h0 = (
    "Payment mode and order cancellation are independent."
)

chi_h1 = (
    "Payment mode and order cancellation are associated."
)

chi_decision = (
    "Reject H0. There is statistical evidence of an association "
    "between payment mode and cancellation."
    if chi_significant
    else
    "Fail to reject H0. There is insufficient statistical evidence "
    "of an association between payment mode and cancellation."
)

print("\n========== TEST 3: CHI-SQUARE ==========")

print("\nObserved frequency table:")
print(observed)

print("\nExpected frequency table:")
print(expected_df.round(2))

print("\nChi-square statistic:", fmt(chi2))
print("Degrees of freedom:", degrees_freedom)
print("p-value:", fmt(chi_p))
print("Significant at 0.05:", chi_significant)
print("Decision:", chi_decision)


# =========================================================
# TEST 4: 95% CONFIDENCE INTERVAL
# =========================================================

delivery_times = df["delivery_time_min"].dropna()

n = len(delivery_times)
sample_mean = delivery_times.mean()
sample_std = delivery_times.std(ddof=1)

margin_of_error = 1.96 * sample_std / np.sqrt(n)

lower_bound = sample_mean - margin_of_error
upper_bound = sample_mean + margin_of_error

print("\n========== TEST 4: CONFIDENCE INTERVAL ==========")

print("Sample size:", n)
print("Sample mean:", fmt(sample_mean))
print("Sample standard deviation:", fmt(sample_std))
print("Margin of error:", fmt(margin_of_error))
print("95% lower bound:", fmt(lower_bound))
print("95% upper bound:", fmt(upper_bound))


# =========================================================
# STEP 5: CREATE MARKDOWN REPORT
# =========================================================

add("# Part A - Hypothesis Testing and Confidence Interval")

add("\n## 1. Weather Normality Test")
add(
    "\nA random sample of 500 delivery-time observations was selected "
    "for each weather category using random_state=42."
)

normality_table = pd.DataFrame([
    {
        "Weather": "Clear",
        "Sample size": len(clear),
        "Shapiro statistic": shapiro_clear.statistic,
        "p-value": shapiro_clear.pvalue,
        "Normal at 0.05": clear_normal
    },
    {
        "Weather": "Rain",
        "Sample size": len(rain),
        "Shapiro statistic": shapiro_rain.statistic,
        "p-value": shapiro_rain.pvalue,
        "Normal at 0.05": rain_normal
    }
])

add(normality_table.to_markdown(index=False, floatfmt=".6f"))

add("\n## 2. Clear Weather vs Rainy Weather")

add(f"\n**Selected test:** {weather_test_name}")
add(f"\n**H0:** {weather_h0}")
add(f"\n**H1:** {weather_h1}")
add(f"\n**Test statistic:** {fmt(weather_test.statistic)}")
add(f"\n**p-value:** {fmt(weather_test.pvalue)}")
add(f"\n**Significance level:** {ALPHA}")
add(f"\n**Decision:** {weather_decision}")
add(f"\n**Interpretation:** {weather_interpretation}")

add("\n## 3. Delivery Time Across Cities")

add(f"\n**Selected test:** {city_test_name}")
add(f"\n**H0:** {city_h0}")
add(f"\n**H1:** {city_h1}")
add(f"\n**Test statistic:** {fmt(city_test.statistic)}")
add(f"\n**p-value:** {fmt(city_test.pvalue)}")
add(f"\n**Significance level:** {ALPHA}")
add(f"\n**Decision:** {city_decision}")

add("\n## 4. Payment Mode and Cancellation")

add("\n### Observed Frequencies")
add(observed.to_markdown())

add("\n### Expected Frequencies")
add(expected_df.to_markdown(floatfmt=".2f"))

add(f"\n**H0:** {chi_h0}")
add(f"\n**H1:** {chi_h1}")
add(f"\n**Chi-square statistic:** {fmt(chi2)}")
add(f"\n**Degrees of freedom:** {degrees_freedom}")
add(f"\n**p-value:** {fmt(chi_p)}")
add(f"\n**Significance level:** {ALPHA}")
add(f"\n**Decision:** {chi_decision}")

add(
    "\nA significant association does not prove that payment mode "
    "causes cancellation. Other variables, such as order value, "
    "customer behaviour or delivery conditions, may influence both."
)

add("\n## 5. 95% Confidence Interval for Mean Delivery Time")

add(f"\n**Sample size (n):** {n}")
add(f"\n**Sample mean:** {fmt(sample_mean)} minutes")
add(f"\n**Sample standard deviation:** {fmt(sample_std)} minutes")
add(f"\n**Margin of error:** {fmt(margin_of_error)} minutes")
add(
    f"\n**95% confidence interval:** "
    f"[{fmt(lower_bound)}, {fmt(upper_bound)}] minutes"
)

add(
    "\nInterpretation: If we repeatedly drew samples using the same "
    "method and constructed intervals in this way, approximately "
    "95% of those intervals would contain the true population mean."
)

add("\n## 6. Type I and Type II Errors")

add(
    "\n- **Type I error:** Concluding that weather affects delivery "
    "time when there is actually no difference between the two "
    "weather groups."
)

add(
    "\n- **Type II error:** Failing to detect a real difference in "
    "delivery time between clear and rainy weather."
)

add("\n## 7. Data and Methodology Notes")

add(
    "\n- All tests use the imputed training dataset only."
    "\n- The weather samples contain 500 observations each."
    "\n- The random seed is fixed at 42."
    "\n- The confidence interval uses the specified normal-approximation "
    "formula with 1.96."
    "\n- Statistical significance does not establish causation."
)

Path("reports").mkdir(exist_ok=True)

with open(
    "reports/partA_hypothesis_tests.md",
    "w",
    encoding="utf-8"
) as file:
    file.write("\n".join(report))

print("\nHypothesis testing report saved:")
print("reports/partA_hypothesis_tests.md")

print("\nPART A HYPOTHESIS TESTING COMPLETED")
