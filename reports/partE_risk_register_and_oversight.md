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
| R10 | Unreviewed automated decisions | A model prediction could lead to unfair or inappropriate customer treatment. | Do not automatically cancel orders, issue refunds, penalise riders, or restrict customers based solely on model output. Require human review. | High |

Risk ratings are qualitative project assessments, not statistically calibrated probabilities.

## 2. Human Oversight Policy — Cancellation Risk

The cancellation model produces a probability between 0 and 1.

The selected classification threshold is **0.58**, chosen using five-fold stratified out-of-fold training predictions from the canonical 34-feature XGBoost pipeline and the assumed false-negative and false-positive costs.

The following three risk bands use evaluated thresholds from the Part B cost sweep:

- **0.30:** lower triage boundary for identifying orders that may need proactive attention.
- **0.58:** selected cancellation decision threshold, which produced the lowest observed cost in the evaluated sweep.

### 2.1 Risk-band thresholds and actions

| Risk band | Cancellation probability | Operational action |
|---|---|---|
| Low | Below 0.30 | No additional action. Continue normal order processing. |
| Medium | 0.30 to below 0.58 | Send a proactive order-confirmation message to the customer. |
| High | 0.58 or above | Escalate to human support for a support call and review. |

These bands are an operational proposal for human oversight, not proof that an intervention will prevent cancellation.

### 2.2 Expected order volumes

The estimates below are derived from 9,568 out-of-fold training predictions from the canonical 34-feature pipeline.

| Risk band | Orders in OOF data | Expected orders per 1,000 | Share |
|---|---:|---:|---:|
| Low | 5,787 | 605 | 60.48% |
| Medium | 2,458 | 257 | 25.69% |
| High | 1,323 | 138 | 13.83% |
| **Total** | **9,568** | **1,000** | **100%** |

Volumes are estimates based on the training out-of-fold score distribution. Actual production volumes may differ.

### 2.3 Cost implications

The Part B cost function assigns:

- False negative (missed cancellation): INR 120.
- False positive (unnecessary intervention): INR 15.

At the selected 0.58 threshold, the confusion outcomes can be decomposed across the three probability bands:

| Risk band | Actual cancellations | Non-cancellations | Model cost contribution |
|---|---:|---:|---:|
| Low | 192 missed cancellations | 5,595 correctly left unflagged | INR 23,040 |
| Medium | 170 missed cancellations at the 0.58 threshold | 2,288 correctly left unflagged | INR 20,400 |
| High | 264 correctly flagged cancellations | 1,059 false-positive flags | INR 15,885 |
| **Total** | **626** | **8,942** | **INR 59,325** |

The total corresponds to INR 6,200.36 per 1,000 orders at threshold 0.58.

For comparison, threshold 0.30 produces a total model cost of INR 73,245, or INR 7,655.20 per 1,000 orders. This is higher than the selected 0.58 threshold under the project's assumed cost function.

The medium band is treated as an operational confirmation-message tier rather than an automatic cancellation decision. Its 170 observed cancellations and 2,288 non-cancellations describe model outcomes in that score range; they do not establish how many cancellations a message would prevent.

The cost function does not include the operating cost of messages or support calls, nor does it measure the effectiveness of those interventions.

### 2.4 Required human review

For high-risk predictions, an authorised staff member should:

1. Verify the current order status and available operational information.
2. Check for independent warning signs, such as preparation or delivery delays.
3. Decide whether customer or restaurant contact is appropriate.
4. Record the review outcome where operational logging is available.
5. Avoid taking adverse action based only on the model probability.

### 2.5 Human oversight and safeguards

- High-risk predictions must trigger human review rather than automatic cancellation, refund or account action.
- Support staff should verify the order context before contacting the customer.
- Medium-risk messages should be neutral, informative and non-coercive.
- Customers must retain the ability to respond or contact support.
- Low-risk orders continue through normal processing; low risk does not guarantee that cancellation will not occur.
- Staff should be able to override model recommendations and record the reason.
- Model predictions should not be used as the sole basis for denying service or applying penalties.

### 2.6 Limitations and monitoring

The expected volumes and cost figures are calculated from synthetic data and out-of-fold predictions. They are not production forecasts.

The project does not measure:
- The cost of a human support call.
- The delivery or operating cost of a confirmation message.
- The effectiveness of either intervention in preventing cancellations.
- The additional workload or response capacity required from support staff.

Before deployment, these actions should be tested through a controlled evaluation. Monitor intervention rates, customer responses, cancellation outcomes, false-positive workload and performance across cities. Review thresholds if the data distribution, model performance or intervention costs change.

Human review remains necessary for consequential decisions.

### 2.7 Prohibited automatic actions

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

### 5.1 Fairness

The fairness audit evaluates ETA error and cancellation classification performance across five cities.

The audit identified differences in selection rates and equal-opportunity measures, including a selection-rate ratio below 0.80. These findings warrant investigation; they do not by themselves prove discrimination.

Limitations:
- The dataset is synthetic.
- Protected demographic attributes are not available.
- Some city-level positive-class samples are limited.
- City-level comparisons cannot establish fairness across all relevant populations.

Before real-world deployment, conduct a fairness assessment using representative and lawfully collected data, with appropriate stakeholder review.

### 5.2 Privacy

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
