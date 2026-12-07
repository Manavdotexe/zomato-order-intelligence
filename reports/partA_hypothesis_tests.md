# Part A - Hypothesis Testing and Confidence Interval

## 1. Weather Normality Test

A random sample of 500 delivery-time observations was selected for each weather category using random_state=42.
| Weather   |   Sample size |   Shapiro statistic |   p-value | Normal at 0.05   |
|:----------|--------------:|--------------------:|----------:|:-----------------|
| Clear     |           500 |            0.965823 |  0.000000 | False            |
| Rain      |           500 |            0.982344 |  0.000009 | False            |

## 2. Clear Weather vs Rainy Weather

**Selected test:** Mann-Whitney U test

**H0:** The delivery-time distributions under clear and rainy weather are the same.

**H1:** The delivery-time distributions under clear and rainy weather are different.

**Test statistic:** 89128.5

**p-value:** 3.99596e-15

**Significance level:** 0.05

**Decision:** Reject H0. The data provides evidence of a difference in delivery times between clear and rainy weather.

**Interpretation:** The test compares the distributions, not strictly the means.

## 3. Delivery Time Across Cities

**Selected test:** Kruskal-Wallis test

**H0:** Delivery-time distributions are the same across all five cities.

**H1:** At least one city's delivery-time distribution is different.

**Test statistic:** 2.99359

**p-value:** 0.558898

**Significance level:** 0.05

**Decision:** Fail to reject H0. There is insufficient statistical evidence of a difference among cities.

## 4. Payment Mode and Cancellation

### Observed Frequencies
| payment_mode   |    0 |   1 |
|:---------------|-----:|----:|
| card           | 1841 |  96 |
| cod            | 1574 | 247 |
| upi            | 4653 | 245 |
| wallet         |  874 |  38 |

### Expected Frequencies
| payment_mode   |       0 |      1 |
|:---------------|--------:|-------:|
| card           | 1810.27 | 126.73 |
| cod            | 1701.86 | 119.14 |
| upi            | 4577.54 | 320.46 |
| wallet         |  852.33 |  59.67 |

**H0:** Payment mode and order cancellation are independent.

**H1:** Payment mode and order cancellation are associated.

**Chi-square statistic:** 182.225

**Degrees of freedom:** 3

**p-value:** 2.91723e-39

**Significance level:** 0.05

**Decision:** Reject H0. There is statistical evidence of an association between payment mode and cancellation.

A significant association does not prove that payment mode causes cancellation. Other variables, such as order value, customer behaviour or delivery conditions, may influence both.

## 5. 95% Confidence Interval for Mean Delivery Time

**Sample size (n):** 9568

**Sample mean:** 53.9166 minutes

**Sample standard deviation:** 14.5575 minutes

**Margin of error:** 0.291697 minutes

**95% confidence interval:** [53.6249, 54.2083] minutes

Interpretation: If we repeatedly drew samples using the same method and constructed intervals in this way, approximately 95% of those intervals would contain the true population mean.

## 6. Type I and Type II Errors

- **Type I error:** Concluding that weather affects delivery time when there is actually no difference between the two weather groups.

- **Type II error:** Failing to detect a real difference in delivery time between clear and rainy weather.

## 7. Data and Methodology Notes

- All tests use the imputed training dataset only.
- The weather samples contain 500 observations each.
- The random seed is fixed at 42.
- The confidence interval uses the specified normal-approximation formula with 1.96.
- Statistical significance does not establish causation.