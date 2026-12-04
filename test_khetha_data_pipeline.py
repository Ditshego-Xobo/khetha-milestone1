import pandas as pd
import numpy as np
from pathlib import Path
from khetha_data_pipeline import KhethaDataPipeline


base_dir = Path(__file__).resolve().parent
claims = pd.read_csv(base_dir / "claims_data.csv")

print("=" * 60)
print("KHETHA MUTUAL - MILESTONE 1 TESTS")
print("=" * 60)


# Test 1: Classification detection
pipeline = KhethaDataPipeline(claims)

assert pipeline.detect_task_type("fraud_label") == "classification"

print("TEST 1 - Classification Detection: PASSED")


# Test 2: Regression detection
assert pipeline.detect_task_type("claim_amount") == "regression"

print("TEST 2 - Regression Detection: PASSED")


# Test 3: Leakage prevention
pipeline.task_type = "classification"
pipeline.isolate_features("fraud_label")

leakage_columns = [
    "claim_id",
    "claim_date",
    "claim_settlement_date",
    "investigation_outcome",
    "fraud_label",
    "claim_amount"
]

for column in leakage_columns:
    assert column not in pipeline.X.columns

print("TEST 3 - Leakage Prevention: PASSED")


# Test 4: Index alignment
assert pipeline.X.index.equals(pipeline.y.index)
assert len(pipeline.X) == len(pipeline.y)

print("TEST 4 - Index Alignment: PASSED")


# Test 5: Train/test splitting
pipeline.split_with_stratification()

assert len(pipeline.X_train) == 8000
assert len(pipeline.X_test) == 2000

print("TEST 5 - Train/Test Splitting: PASSED")


# Test 6: No index overlap
assert len(
    pipeline.X_train.index.intersection(
        pipeline.X_test.index
    )
) == 0

print("TEST 6 - No Index Overlap: PASSED")


# Test 7: Stratification
original_ratio = pipeline.y.mean()
train_ratio = pipeline.y_train.mean()
test_ratio = pipeline.y_test.mean()

assert abs(original_ratio - train_ratio) < 0.001
assert abs(original_ratio - test_ratio) < 0.001

print("TEST 7 - Stratification: PASSED")


# Test 8: Representativeness
report = pipeline.check_representativeness([
    "province",
    "claim_type",
    "submission_channel",
    "vehicle_age_years",
    "policyholder_tenure_months",
    "prior_claims_count",
    "tracking_device_installed"
])

assert len(report) == 7

for feature, result in report.items():
    assert "flagged" in result

print("TEST 8 - Representativeness: PASSED")


# Test 9: Class imbalance
imbalance = pipeline.check_class_imbalance()

assert imbalance["minority_percentage"] < 5
assert imbalance["flagged"] is True
assert imbalance["imbalance_ratio"] > 1

print("TEST 9 - Class Imbalance: PASSED")


# Test 10: Missing target rejection
invalid_data = claims.copy()
invalid_data.loc[0, "fraud_label"] = np.nan

invalid_pipeline = KhethaDataPipeline(invalid_data)

try:
    invalid_pipeline.detect_task_type("fraud_label")
except AssertionError:
    print("TEST 10 - Missing Target Rejection: PASSED")
else:
    raise AssertionError("Missing target was not rejected")


# Test 11: Invalid regression dtype
invalid_data = claims.copy()
invalid_data["claim_amount"] = "invalid"

invalid_pipeline = KhethaDataPipeline(
    invalid_data,
    task_type="regression"
)

try:
    invalid_pipeline.isolate_features("claim_amount")
except AssertionError:
    print("TEST 11 - Invalid Data Type Rejection: PASSED")
else:
    raise AssertionError("Invalid data type was not rejected")


# Test 12: Complete regression pipeline
regression_pipeline = KhethaDataPipeline(claims)

regression_pipeline.run(
    target_col="claim_amount",
    key_features=["province", "prior_claims_count"]
)

assert regression_pipeline.task_type == "regression"
assert len(regression_pipeline.X_train) == 8000
assert len(regression_pipeline.X_test) == 2000

print("TEST 12 - Regression Pipeline: PASSED")


print("\n" + "=" * 60)
print("ALL 12 TESTS PASSED SUCCESSFULLY")
print("MILESTONE 1 VALIDATION COMPLETE")
print("=" * 60)