import os
import time
import numpy as np
import pandas as pd
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier, GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator

def main():
    spark = (
        SparkSession.builder
        .appName("Indian_Ecommerce_RTO_BigData_DAT507")
        .config("spark.sql.shuffle.partitions", "4")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    df_raw = spark.read.csv("data/Amazon Sale Report.csv", header=True, inferSchema=True)
    print(f"Loaded records: {df_raw.count():,} | Columns: {len(df_raw.columns)}")

    drop_cols = ["index", "Unnamed: 22", "fulfilled-by", "ship-country", "currency"]
    df_trimmed = df_raw.drop(*[c for c in drop_cols if c in df_raw.columns])

    state_expr = F.upper(F.trim(F.coalesce(F.col("ship-state"), F.lit("UNKNOWN"))))
    clean_state_col = (
        F.when(state_expr.isin("DELHI", "NEW DELHI"), "Delhi")
        .when(state_expr.isin("ORISSA", "ODISHA"), "Odisha")
        .when(state_expr.isin("PONDICHERRY", "PUDUCHERRY"), "Puducherry")
        .when(state_expr.isin("JAMMU & KASHMIR", "JAMMU AND KASHMIR"), "Jammu & Kashmir")
        .when(state_expr == "AR", "Arunachal Pradesh")
        .when(state_expr == "NL", "Nagaland")
        .when(state_expr.isin("PB", "PUNJAB/MOHALI/ZIRAKPUR"), "Punjab")
        .when(state_expr.isin("RJ", "RAJSTHAN", "RAJSHTHAN"), "Rajasthan")
        .when(state_expr == "CHATTISGARH", "Chhattisgarh")
        .when(state_expr == "UTTARANCHAL", "Uttarakhand")
        .when(state_expr == "TAMILNADU", "Tamil Nadu")
        .when(state_expr == "WESTBENGAL", "West Bengal")
        .when(state_expr == "APO", "Armed Forces / APO")
        .otherwise(F.initcap(state_expr))
    )

    rto_statuses = [
        "Cancelled",
        "Shipped - Returned to Seller",
        "Shipped - Returning to Seller",
        "Shipped - Rejected by Buyer",
        "Shipped - Lost in Transit",
        "Shipped - Damaged"
    ]

    df_clean = (
        df_trimmed
        .withColumn("clean_state", clean_state_col)
        .withColumn("order_date", F.to_date(F.col("Date"), "MM-dd-yy"))
        .withColumn("month_num", F.coalesce(F.month("order_date"), F.lit(4)))
        .withColumn("day_of_week", F.coalesce(F.dayofweek("order_date"), F.lit(3)))
        .withColumn("is_weekend", F.when(F.col("day_of_week").isin(1, 7), 1).otherwise(0))
        .withColumn("has_promotion", F.when(F.col("promotion-ids").isNotNull(), 1).otherwise(0))
        .withColumn(
            "promo_count",
            F.when(F.col("promotion-ids").isNull(), 0)
            .otherwise(F.size(F.split(F.col("promotion-ids"), ",")))
        )
        .withColumn("is_b2b", F.when(F.col("B2B") == True, 1).otherwise(0))
        .withColumn("amount_clean", F.coalesce(F.col("Amount").cast("double"), F.lit(0.0)))
        .withColumn("qty_clean", F.coalesce(F.col("Qty").cast("int"), F.lit(0)))
        .withColumn("is_cancelled", F.when(F.col("Status").isin(rto_statuses), 1).otherwise(0))
        .withColumnRenamed("Sales Channel ", "sales_channel")
        .withColumnRenamed("ship-service-level", "ship_service_level")
    )

    # benchmark spark catalyst caching
    num_partitions = df_clean.rdd.getNumPartitions()
    t0 = time.time()
    _ = df_clean.groupBy("clean_state", "Category").agg(F.sum("amount_clean"), F.avg("is_cancelled")).collect()
    uncached_sec = time.time() - t0

    df_clean.cache()
    _ = df_clean.count()
    t1 = time.time()
    _ = df_clean.groupBy("clean_state", "Category").agg(F.sum("amount_clean"), F.avg("is_cancelled")).collect()
    cached_sec = time.time() - t1
    print(f"Partitions: {num_partitions} | Uncached: {uncached_sec:.3f}s | Cached: {cached_sec:.3f}s ({uncached_sec/cached_sec:.2f}x speedup)")

    df_clean.createOrReplaceTempView("ecommerce_orders")

    summary_kpi = spark.sql("""
        SELECT
            COUNT(*) AS total_orders,
            SUM(CASE WHEN is_cancelled = 0 THEN 1 ELSE 0 END) AS fulfilled_orders,
            SUM(CASE WHEN is_cancelled = 1 THEN 1 ELSE 0 END) AS failed_orders,
            ROUND(AVG(is_cancelled) * 100, 2) AS rto_rate_pct,
            ROUND(SUM(CASE WHEN is_cancelled = 0 THEN amount_clean ELSE 0 END) / 1e7, 2) AS realized_rev_cr,
            ROUND(SUM(CASE WHEN is_cancelled = 1 THEN amount_clean ELSE 0 END) / 1e5, 2) AS leaked_rev_lakhs
        FROM ecommerce_orders
    """)
    summary_kpi.show()

    # leak-free pre-dispatch ml pipeline
    cat_cols = ["Fulfilment", "sales_channel", "ship_service_level", "Category", "Size", "clean_state"]
    num_cols = ["qty_clean", "month_num", "day_of_week", "is_weekend", "has_promotion", "promo_count", "is_b2b"]

    df_ml = df_clean.fillna("Unknown", subset=cat_cols).withColumn("label", F.col("is_cancelled").cast("double"))
    train_df, test_df = df_ml.randomSplit([0.8, 0.2], seed=42)

    indexers = [StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep") for c in cat_cols]
    encoders = [OneHotEncoder(inputCol=f"{c}_idx", outputCol=f"{c}_ohe") for c in cat_cols]
    assembler = VectorAssembler(inputCols=[f"{c}_ohe" for c in cat_cols] + num_cols, outputCol="raw_features")
    scaler = StandardScaler(inputCol="raw_features", outputCol="features", withMean=False, withStd=True)

    prep_pipeline = Pipeline(stages=indexers + encoders + [assembler, scaler]).fit(train_df)
    train_ready = prep_pipeline.transform(train_df).select("features", "label").cache()
    test_ready = prep_pipeline.transform(test_df).select("features", "label").cache()

    classifiers = {
        "Logistic Regression": LogisticRegression(maxIter=30, regParam=0.01),
        "Random Forest": RandomForestClassifier(numTrees=60, maxDepth=8, seed=42),
        "Gradient-Boosted Trees": GBTClassifier(maxIter=40, maxDepth=6, seed=42)
    }

    auc_eval = BinaryClassificationEvaluator(metricName="areaUnderROC")
    acc_eval = MulticlassClassificationEvaluator(metricName="accuracy")
    prec_eval = MulticlassClassificationEvaluator(metricName="weightedPrecision")
    rec_eval = MulticlassClassificationEvaluator(metricName="weightedRecall")
    f1_eval = MulticlassClassificationEvaluator(metricName="f1")

    for name, clf in classifiers.items():
        model = clf.fit(train_ready)
        preds = model.transform(test_ready)
        print(
            f"{name:24s} | Acc: {acc_eval.evaluate(preds)*100:.2f}% | "
            f"Prec: {prec_eval.evaluate(preds)*100:.2f}% | Rec: {rec_eval.evaluate(preds)*100:.2f}% | "
            f"F1: {f1_eval.evaluate(preds)*100:.2f}% | AUC: {auc_eval.evaluate(preds):.4f}"
        )

    spark.stop()

if __name__ == "__main__":
    main()