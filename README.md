# Indian E-Commerce Revenue & Order Cancellation (RTO) Intelligence Using Apache PySpark

**Course:** Big Data Systems (`DAT507`)  
**Author:** Rishav Singh (`25PG00076`) — M.Sc. Data Science (2025–2027), Chanakya University, Bengaluru  
**Tech Stack:** Apache PySpark, Spark SQL, Spark MLlib, Scikit-Learn, Plotly, Streamlit

---

## Executive Overview
Return-to-Origin (RTO) and pre-delivery order cancellations erode Indian e-commerce profit margins through wasted forward/reverse logistics and blocked inventory. This project builds an end-to-end distributed big data pipeline on **128,975 real Indian e-commerce transactions** (`Amazon Sale Report.csv`, March 31 – June 29, 2022) to diagnose revenue leakage across states, apparel categories, fulfilment channels, and promotion cohorts, and deploys a **leak-free pre-dispatch ML classifier** to flag high-risk orders before warehouse handoff.

---

## Repository Structure

```text
indian-ecommerce-rto-pyspark/
├── README.md
├── requirements.txt
├── pipeline_pyspark.py
├── app.py
├── Big_Data_Final_project.ipynb
└── charts/
    ├── 00_spark_caching_benchmark.png
    ├── 01_top_states_revenue_rto.png
    ├── 02_category_revenue_aov.png
    ├── 03_fulfilment_shipping_rto.png
    ├── 04_promotion_segment_impact.png
    ├── 05_daily_orders_rto_trend.png
    ├── 06_apparel_size_volume_rto.png
    ├── 07_mllib_model_evaluation.png
    ├── 08_roc_and_feature_importance.png
    ├── 09_financial_rto_recovery.png
    └── 10_executive_poster_dashboard.png
```

---

## Key Quantitative Findings

| Metric / Dimension | Empirical Result | Operational Significance |
| :--- | :--- | :--- |
| **Total Orders Analyzed** | **1,28,975 orders** (`1,16,649` units) | 24 raw fields standardized into 38 Indian States/UTs |
| **Realized Revenue** | **₹7.03 Crore** (`1,08,528` fulfilled) | Fulfilled Average Order Value (AOV): **₹662.99** |
| **RTO / Cancellation Leakage** | **₹83.07 Lakh** (`20,447` failed) | **15.85%** overall cancellation + RTO failure rate |
| **Spark Catalyst Caching** | **1.86x Speedup** (`2.127s → 1.144s`) | In-memory persistence accelerates multi-dimensional group-bys |
| **Regional Revenue vs. Risk** | **Maharashtra (`₹1.21 Cr`) & Karnataka (`₹95.23L`)** | Top 2 states drive `30.7%` revenue; **Kerala (`19.10%`)** & **AP (`18.23%`)** lead RTO |
| **Category Dominance** | **Set (`₹3.50 Cr`) & Kurta (`₹1.91 Cr`)** | Top 2 apparel categories contribute **77.0%** of realized revenue |
| **Fulfilment Channel Gap** | **Merchant (`22.85%`) vs. Amazon (`12.89%`)** | Seller-fulfilled standard shipping exhibits nearly 2x RTO rate |
| **Promotion Retention Lift** | **Promo (`3.02%` B2C) vs. No Promo (`36.80%` B2C)** | Applying promotional codes cuts B2C cancellation risk by **12x** |
| **Best MLlib Model (GBT)** | **94.00% Accuracy \| 0.9302 ROC-AUC** | **98.92% precision** (`2,570` TP vs. only `28` FP); recovers **₹52.15 Lakh** |

---

## Distributed PySpark MLlib Benchmark (`n = 25,868` Test Split)

To prevent target leakage, post-dispatch outcome columns (`Courier Status`, post-cancellation `Amount = 0`) were strictly excluded. Features were transformed via `StringIndexer → OneHotEncoder → VectorAssembler → StandardScaler`:

| Model | Accuracy (%) | Weighted Precision (%) | Weighted Recall (%) | F1-Score (%) | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 93.90% | 94.25% | 93.90% | 93.30% | 0.9247 |
| Random Forest (`60 trees`) | 93.97% | 94.32% | 93.97% | 93.38% | 0.9274 |
| **Gradient-Boosted Trees** | **94.00%** | **94.32%** | **94.00%** | **93.43%** | **0.9302** |

---

## Quickstart & Execution

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Place dataset (`Amazon Sale Report.csv`) inside `data/` and run the distributed PySpark ETL, Spark SQL & MLlib pipeline:**
   ```bash
   python pipeline_pyspark.py
   ```

3. **Launch the interactive Streamlit Executive Dashboard & Live Pre-Dispatch RTO Simulator:**
   ```bash
   streamlit run app.py
   ```