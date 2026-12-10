# Responsible AI Risk Register and Human Oversight

## 1. Risk Register

| ID | Risk | Potential impact | Mitigation and control | Residual risk |
|---|---|---|---|---|
| R01 | False negative in cancellation prediction | A likely cancellation may not receive attention. | Monitor recall and false-negative rates. Review model performance periodically. | Medium |
| R02 | False positive in cancellation prediction | An order may be unnecessarily flagged, wasting staff time or causing customer concern. | Require human review before any intervention. Monitor precision and false-positive rates. | Medium |
| R03 | Unequal performance across cities | Prediction quality may vary between locations and affect service quality. | Conduct city-level fairness audits and monitor group-level performance. Investigate material disparities. | High |
| R04 | Data drift | Changes in ordering patterns, weather, restaurants, or customers may reduce model reliability. | Run KS and PSI checks. Investigate significant drift and evaluate whether retraining is needed. | Medium |
| R05 | Personal information exposure | Identifiers or sensitive details could be exposed through logs or support messages. | Avoid logging request bodies and customer identifiers. Mask email addresses, phone numbers, and card-like numbers in support output. | Medium |
| R06 | Prompt injection or malicious support input | The support assistant could be manipulated into ignoring its intended restrictions. | Apply input security checks, content checks, and output filtering. Test against adversarial inputs. | Medium |
| R07 | Incorrect or unsupported policy answer | A customer could receive inaccurate information about refunds or delivery issues. | Use retrieval-grounded responses, a similarity threshold, source references, and refusal when evidence is insufficient. | Medium |
| R08 | Service or model failure | Prediction or support endpoints may become unavailable or return errors. | Use health checks, structured logs, error counters, latency monitoring, and generic failure responses. | Medium |
| R09 | Synthetic-data limitations | Test performance may not represent real operational performance. | Clearly disclose synthetic data. Validate on representative real-world data before deployment. | High |
| R10 | Unreviewed automated decisions | A model prediction could lead to unfair or inappropriate customer treatment. | Do not automatically cancel orders, issue refunds, penalize riders, or restrict customers based solely on model output. Require human review. | High |

Risk ratings are qualitative project assessments, not statistically calibrated probabilities.

## 2. Human Oversight Policy — Cancellation Risk

The cancellation model produces a probability between 0 and 1. The existing classification threshold is 0.58, selected through five-fold stratified out-of-fold training predictions from the canonical 34-feature pipeline using assumed false-negative and false-positive costs.

The following probability bands are provisional operational guidance for the capstone. They are not independently validated business thresholds.

| Risk band | Probability | Suggested handling |
|---|---:|---|
| Low | Below 0.30 | No cancellation-risk escalation. Continue normal order monitoring. |
| Medium | 0.30 to below 0.58 | Keep under normal monitoring. A staff member may review if other operational warning signs exist. |
| High | 0.58 or above | Flag for human review. Check order status and relevant operational context before taking action. |

### Required human review

For high-risk predictions, an authorised staff member should:

1. Verify the current order status and available operational information.
2. Check whether there are independent warning signs, such as preparation or delivery delays.
3. Decide whether a customer or restaurant contact is appropriate.
4. Record the review outcome where operational logging is available.
5. Avoid taking adverse action based only on the model probability.

### Prohibited automatic actions

The cancellation-risk score must not independently:

- Cancel an order.
- Deny a refund.
- Penalise or suspend a rider, restaurant, or customer.
- Restrict a customer's account.
- Make a final determination about customer or rider fault.

A human decision-maker remains responsible for consequential actions.

## 3. Human Oversight Policy — ETA Prediction

ETA predictions are estimates, not guarantees.

- Display the predicted delivery time as an estimate.
- Do not use an ETA prediction alone to penalise a rider or restaurant.
- Where a prediction appears inconsistent with the live order status, staff should verify the operational information.
- Monitor prediction errors overall and by city.
- Reassess the model if errors increase or input distributions change materially.

## 4. Human Oversight Policy — Support Assistant

- Responses should be grounded in retrieved help-centre documents.
- If evidence is insufficient, the system should refuse to provide a definitive policy answer.
- Sensitive, disputed, or unusual refund and account cases should be escalated to a human support agent.
- Security checks and output filtering should remain enabled.
- The current implementation returns retrieved policy text; it does not use a live generative LLM.

## 5. Fairness and Privacy Controls

### Fairness

The fairness audit evaluates ETA error and cancellation classification performance across five cities.

The audit identified differences in selection rates and equal-opportunity measures, including a selection-rate ratio below 0.80. These findings warrant investigation; they do not by themselves prove discrimination.

Limitations:
- The dataset is synthetic.
- Protected demographic attributes are not available.
- Some city-level positive-class samples are limited.
- City-level comparisons cannot establish fairness across all relevant populations.

Before real-world deployment, conduct a fairness assessment using representative and lawfully collected data, with appropriate stakeholder review.

### Privacy

The project distinguishes:
- **Direct or linkable identifiers:** order IDs and customer IDs.
- **Entity identifiers:** restaurant IDs.
- **Quasi-identifiers:** timestamps, city, order value, distance, payment mode, and potentially identifying free text.
- **Other operational fields:** synthetic order and model features that may still become sensitive when combined with other information.

Controls:
- Prediction logs contain timestamp, model version, endpoint, prediction, confidence, and latency.
- Raw request bodies and customer/order identifiers are not written to prediction logs.
- Support output filtering masks common email, phone, and card-like patterns.
- Access to operational data and model artifacts should be restricted.

Removing identifiers from logs is a data-minimisation measure; it does not make all underlying data anonymous.

## 6. Monitoring and Review Triggers

Review the system when any of the following occurs:

- ETA prediction error increases materially.
- Cancellation PR-AUC, recall, or precision deteriorates.
- A city-level performance gap becomes larger or persistent.
- KS or PSI indicates material input drift.
- API error rates or latency increase.
- Support retrieval repeatedly returns incorrect or insufficient policy evidence.
- A privacy or security incident is detected.

Any retraining or threshold change should be evaluated, documented, tested, and approved before release.

## 7. Overall Responsible AI Statement

This project is an educational capstone built using synthetic data. Its evaluation results demonstrate the implemented methods and testing process, not validated real-world performance.

The system is decision-support software. Human oversight is required for consequential decisions. Production use would require representative data validation, privacy and security review, fairness assessment, stakeholder approval, and ongoing monitoring.