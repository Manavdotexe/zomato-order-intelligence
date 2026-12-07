# Zomato Order Intelligence Platform

An end-to-end AI/ML capstone project focused on delivery-time prediction, cancellation-risk prediction, customer and restaurant intelligence, and an AI-powered customer support assistant.

**Project duration:** 1 December 2026 – 20 December 2026

## 1. Project Overview

The Zomato Order Intelligence Platform is designed to demonstrate how machine learning and data analytics can support food-delivery operations.

The project covers:

- Delivery-time prediction using regression.
- Order cancellation-risk prediction using classification.
- Customer and restaurant segmentation.
- Anomaly detection.
- Recommendation systems.
- Support ticket classification and prioritisation.
- Retrieval-Augmented Generation (RAG) for policy-based customer support.
- Model deployment, monitoring, and MLOps practices.

**Dataset disclaimer:** This project uses fictional, synthetically generated data for educational and demonstration purposes. It does not contain actual Zomato customer records, operational data, or official Zomato policies.

## 2. Project Structure

```text
zomato-order-intelligence/
│
├── app/                  # Application and API implementation
├── data/                 # Synthetic datasets and processed data
├── docs/                 # Project documentation
├── experiments/          # Experiment configurations and results
├── guardrails/           # AI assistant safety and validation
├── logs/                 # Application and experiment logs
├── mlops/                # Model monitoring and MLOps components
├── models/               # Trained model artifacts
├── prompts/              # AI assistant prompts
├── reports/              # Data analysis and experiment reports
├── scripts/              # Executable project scripts
├── src/                  # Source code and reusable modules
├── tests/                # Automated tests
│
├── .gitignore
└── README.md
```

## 3. Dataset Documentation

All datasets are generated using `data/generate_data.py`.

### 3.1 Orders Dataset — `orders.csv`

The primary dataset contains order-level information used for data analysis and predictive modelling.

| Column | Description |
|---|---|
| `order_id` | Unique identifier assigned to an order |
| `customer_id` | Identifier of the customer who placed the order |
| `restaurant_id` | Identifier of the restaurant fulfilling the order |
| `order_ts` | Date and time when the order was placed |
| `city` | City associated with the order |
| `items` | Number of items in the order |
| `order_value_inr` | Total order value in Indian rupees |
| `distance_km` | Delivery distance in kilometres |
| `prep_time_min` | Restaurant food preparation time in minutes |
| `rider_load` | Rider workload indicator |
| `weather` | Weather condition associated with the order |
| `payment_mode` | Payment method used for the order |
| `promo_used` | Indicates whether a promotional offer was used |
| `delivery_time_min` | Delivery duration in minutes |
| `cancelled` | Indicates whether the order was cancelled |
| `refund_issued` | Indicates whether a refund was issued |

### 3.2 Other Generated Datasets

| File | Description |
|---|---|
| `restaurants.csv` | Restaurant-level reference information |
| `customers.csv` | Customer-level reference information |
| `interactions.csv` | Customer-item interaction data for recommendation experiments |
| `tickets.csv` | Synthetic customer support ticket records |
| `help_center.json` | Synthetic help-centre and policy documents for the support assistant |
| `golden_set.json` | Evaluation questions and expected answers for RAG evaluation |
| `anomaly_truth.csv` | Ground-truth labels for anomaly detection evaluation |

### 3.3 Processed Datasets

| File | Description |
|---|---|
| `train.csv` | Training split produced after data cleaning |
| `test.csv` | Held-out testing split produced after data cleaning |
| `train_imputed.csv` | Training data after missing-value imputation and outlier flagging |
| `test_imputed.csv` | Testing data after applying training-derived imputation and outlier boundaries |
| `train_enriched.csv` | Training data merged with restaurant and customer information |
| `test_enriched.csv` | Testing data merged with restaurant and customer information |

## 4. Part A — Data Foundation and Statistical Audit

Part A establishes the data foundation for subsequent modelling tasks.

### 4.1 Data Cleaning

The cleaning pipeline performs the following operations:

1. Removes exact duplicate records.
2. Standardises string values, city names, and missing weather labels.
3. Corrects currency and timestamp data types.
4. Removes impossible records, including orders with zero items and observed non-positive delivery distances.

The cleaning audit is automatically generated at:

`reports/partA_data_audit.md`

### 4.2 Train-Test Split

The cleaned dataset is divided into:

- Training set: 80%
- Testing set: 20%

The split uses stratification on the `cancelled` target column.

Random state: `42`

### 4.3 Missing-Value Imputation

Missing values are handled using training-set statistics only.

- Numeric columns: Median imputation.
- Weather: Mode imputation.

The same training-derived values are applied to the testing dataset to prevent data leakage.

### 4.4 Outlier Detection

The Interquartile Range (IQR) method is used to identify order-value outliers.

Outlier boundaries are calculated using the training dataset and applied to both training and testing datasets.

Outliers are flagged rather than removed.

### 4.5 Data Enrichment

Training and testing datasets are separately merged with restaurant and customer reference tables.

Merge validation ensures that records are matched without introducing missing values or changing the number of orders.

### 4.6 Exploratory Data Analysis

EDA includes:

- Distribution and skewness analysis.
- Log transformations.
- Correlation analysis.
- Data quality assessment across accuracy, completeness, consistency, and timeliness.

Report: `reports/partA_eda.md`

### 4.7 Statistical Hypothesis Testing

The following statistical tests are performed:

- Shapiro-Wilk test for normality.
- Mann-Whitney U test for weather-based delivery-time comparison.
- Kruskal-Wallis test for city-based delivery-time comparison.
- Chi-square test for payment-mode and cancellation association.
- 95% confidence interval estimation for mean delivery time.

Report: `reports/partA_hypothesis_tests.md`

### 4.8 Aggregation

Pandas and NumPy are used to calculate city-wise and weather-wise delivery metrics.

The outputs are stored in:

- `reports/partA_city_weather_aggregation.csv`
- `reports/partA_city_late_deliveries.csv`
- `reports/partA_numpy_mean_matrix.csv`

## 5. Environment Setup

### Prerequisites

- Python 3.12
- Git
- Visual Studio Code or another Python-compatible editor

### Create and activate the virtual environment

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Install core dependencies

```powershell
python -m pip install numpy pandas scipy scikit-learn joblib tabulate
```

Additional dependencies will be installed as required by individual project components.

## 6. Running Part A

Run commands from the project root directory.

Set the Python module path:

```powershell
$env:PYTHONPATH = "."
```

Generate synthetic data:

```powershell
python data/generate_data.py
```

Run the cleaning and preprocessing pipeline:

```powershell
python scripts/partA_cleaning.py
```

Run the data merging pipeline:

```powershell
python scripts/partA_merge.py
```

Run aggregation:

```powershell
python scripts/partA_aggregation.py
```

Run exploratory data analysis:

```powershell
python scripts/partA_eda.py
```

Run statistical hypothesis tests:

```powershell
python scripts/partA_hypothesis_tests.py
```

## 7. Reproducibility

The project uses a fixed random state for the train-test split to support reproducibility.

Training-derived preprocessing statistics are applied consistently to testing data.

The project uses synthetic data generation so that experiments can be reproduced without access to private production datasets.

## 8. Project Status

The project is being developed in stages as part of the AI/ML capstone.

| Part | Scope |
|---|---|
| Part A | Data foundation and statistical audit |
| Part B | Predictive modelling |
| Part C | Customer and restaurant intelligence |
| Part D | AI-powered support assistant |
| Part E | Deployment, monitoring, and MLOps |

Further implementation details, evaluation metrics, and experiment results will be documented as each stage is completed.

---

**Note:** This is an educational capstone project. All datasets and policy documents are synthetic and must not be interpreted as official Zomato information.