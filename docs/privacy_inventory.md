# Privacy Inventory and Data Classification

## 1. Purpose

This document classifies the fields in the synthetic datasets used by the Zomato Order Intelligence Platform.

The classification identifies fields that directly identify records or entities, fields that may contribute to identification when combined with other information, and fields that do not directly identify an individual.

All datasets in this project are synthetic and do not contain actual Zomato customer records.

## 2. Classification Definitions

| Classification | Definition |
|---|---|
| Direct identifier | A field that identifies a particular record, person, account or entity, or provides a linkable identifier. |
| Quasi-identifier | A field that may not identify someone independently but could contribute to identification when combined with other information. |
| Non-identifying | A field that does not directly identify a person or provide a meaningful identifying combination in this synthetic dataset. |

**Important distinction:** A restaurant identifier identifies a business entity, not necessarily a person. It is classified as a linkable entity identifier rather than a personal identifier.

## 3. CSV Dataset Classification

### 3.1 orders.csv

| Column | Classification | Reason |
|---|---|---|
| order_id | Direct identifier | Unique identifier for an order record. |
| customer_id | Direct identifier | Linkable customer identifier. |
| restaurant_id | Direct identifier | Linkable restaurant entity identifier. |
| order_ts | Quasi-identifier | Timestamp can contribute to identification when combined with other information. |
| city | Quasi-identifier | Geographic information that may narrow identification. |
| items | Non-identifying | Number of items in an order. |
| order_value_inr | Quasi-identifier | Transaction value may contribute to identification when combined with other fields. |
| distance_km | Quasi-identifier | Delivery distance may contribute to identification when combined with location and timing. |
| prep_time_min | Non-identifying | Restaurant preparation duration. |
| rider_load | Non-identifying | Operational workload indicator. |
| weather | Non-identifying | Weather category. |
| payment_mode | Quasi-identifier | Transaction-related information that may contribute to identification. |
| promo_used | Non-identifying | Promotion usage indicator. |
| delivery_time_min | Non-identifying | Delivery duration. |
| cancelled | Non-identifying | Order cancellation outcome. |
| refund_issued | Non-identifying | Refund outcome indicator. |

### 3.2 customers.csv

| Column | Classification | Reason |
|---|---|---|
| customer_id | Direct identifier | Linkable customer identifier. |
| city | Quasi-identifier | Geographic information. |
| monthly_orders | Quasi-identifier | Behavioural aggregate that may contribute to identification. |
| avg_order_value_inr | Quasi-identifier | Customer spending aggregate. |
| promo_share | Quasi-identifier | Behavioural aggregate. |
| late_night_share | Quasi-identifier | Behavioural aggregate that may reveal usage patterns. |

### 3.3 restaurants.csv

| Column | Classification | Reason |
|---|---|---|
| restaurant_id | Direct identifier | Linkable restaurant entity identifier; not inherently a personal identifier. |
| cuisine | Non-identifying | Restaurant category. |
| rating | Non-identifying | Restaurant rating. |
| avg_prep_min | Non-identifying | Average preparation duration. |
| price_tier | Non-identifying | Restaurant price category. |

### 3.4 interactions.csv

| Column | Classification | Reason |
|---|---|---|
| user_id | Direct identifier | Linkable user identifier. |
| restaurant_id | Direct identifier | Linkable restaurant entity identifier. |
| rating | Non-identifying | Interaction rating value. |

### 3.5 tickets.csv

| Column | Classification | Reason |
|---|---|---|
| ticket_id | Direct identifier | Unique support ticket identifier. |
| text | Quasi-identifier | Free text may contain personal or identifying information in a real system. |
| category | Non-identifying | Support ticket classification label. |

### 3.6 anomaly_truth.csv

| Column | Classification | Reason |
|---|---|---|
| order_id | Direct identifier | Linkable order identifier. |

## 4. JSON Dataset Classification

### 4.1 help_center.json

| Key | Classification | Reason |
|---|---|---|
| doc_id | Direct identifier | Unique policy-document identifier. |
| text | Non-identifying | Synthetic policy and help-centre content; real free-text documents would require separate review for possible personal information. |

### 4.2 golden_set.json

| Key | Classification | Reason |
|---|---|---|
| question | Quasi-identifier | Free-text questions could contain personal information if sourced from real customer interactions. |
| expected_doc_id | Direct identifier | Linkable policy-document identifier. |

## 5. Prediction Logging and Privacy Decision

### Logging decision

The API prediction log does not store request bodies, customer identifiers, order identifiers, restaurant identifiers, timestamps supplied by customers, or other raw input features.

The JSON Lines prediction log stores only:

| Field | Purpose |
|---|---|
| timestamp_utc | Time at which the prediction was recorded. |
| model_version | Model version used for the prediction. |
| endpoint | API endpoint that generated the prediction. |
| prediction | Prediction output. |
| confidence | Prediction confidence or probability, where applicable. |
| latency_ms | Request processing latency in milliseconds. |

No customer, order or restaurant identifiers are included in the prediction log.

**Decision:** Identifiers are not stored in prediction logs, either in raw or pseudonymised form.

This is a data-minimisation decision. The monitoring workflow does not require customer-level identifiers to calculate request counts, prediction latency, error rates or the recent cancellation-flag rate.

## 6. Pseudonymisation vs Anonymisation

### Pseudonymisation

Pseudonymisation replaces direct identifiers with artificial identifiers or tokens. The data may still be linked to the original individual if additional information, such as a mapping table, is available.

Pseudonymised information should therefore not automatically be treated as anonymous.

### Anonymisation

Anonymisation irreversibly removes or transforms identifying information so that an individual cannot reasonably be identified using available means and auxiliary information.

True anonymisation is more demanding than replacing a name or identifier.

## 7. Privacy Risks and Controls

| Risk | Control |
|---|---|
| Customer identifiers appearing in application logs | Do not log raw request bodies or customer identifiers. |
| Free-text support messages containing personal information | Apply output filtering and review real-world text before storage or processing. |
| Re-identification through combinations of quasi-identifiers | Minimise collection and restrict access to detailed records. |
| Linkage between customer and order records | Restrict access to linkable identifiers and use them only where operationally necessary. |
| Sensitive information entering future production datasets | Establish data validation, retention and access-control procedures before production use. |

## 8. Limitations

- This inventory describes the current synthetic dataset schemas.
- Classification can change when additional fields or real customer data are introduced.
- Free-text fields require contextual inspection; they cannot be guaranteed free of personal information solely from their schema.
- The absence of identifiers in prediction logs reduces linkage risk but does not, by itself, establish that every log field is anonymous.
- This document is an educational privacy assessment, not a legal compliance certification.

## 9. Conclusion

The project follows a data-minimisation approach for prediction logging by excluding raw request data and linkable customer, order and restaurant identifiers.

The dataset inventory distinguishes direct record/entity identifiers, quasi-identifiers and non-identifying operational fields. Any future transition from synthetic data to real customer data requires a new privacy assessment, access controls, retention policies and appropriate legal review.